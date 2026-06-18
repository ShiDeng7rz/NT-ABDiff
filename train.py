import argparse
import os
import shutil

import torch
import torch.utils.tensorboard
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from diffab.datasets import get_dataset
from diffab.models import get_model
from diffab.utils.data import *
from diffab.utils.misc import *
from diffab.utils.retrieval import load_retrieval_bank, build_retrieved_cdr_tensor
from diffab.utils.train import *

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def _is_retrieval_training(config):
    return config.model.get('cdr_type', 'random') == 'retrieval'


def _load_retrieval_banks_if_needed(config, logger):
    if not _is_retrieval_training(config):
        return None, None

    if 'retrieval' not in config:
        raise ValueError('config.retrieval is required when model.cdr_type == "retrieval"')
    if 'train_path' not in config.retrieval or 'val_path' not in config.retrieval:
        raise ValueError('config.retrieval.train_path and config.retrieval.val_path are required')

    topk = int(config.model.get('n', 8))
    train_bank = load_retrieval_bank(config.retrieval.train_path, topk=topk)
    val_bank = load_retrieval_bank(config.retrieval.val_path, topk=topk)
    logger.info('Loaded retrieval train bank: %s (%d queries)' % (config.retrieval.train_path, len(train_bank)))
    logger.info('Loaded retrieval val bank: %s (%d queries)' % (config.retrieval.val_path, len(val_bank)))
    return train_bank, val_bank


def _attach_retrieval_tensors(batch, retrieval_bank, config):
    if retrieval_bank is None:
        return batch
    if 'id' not in batch:
        raise KeyError("batch['id'] is required for retrieval training")

    retrieved_cdr_aa, retrieved_template_mask, retrieved_template_count = build_retrieved_cdr_tensor(
        query_ids=batch['id'],
        generate_flag=batch['generate_flag'],
        retrieval_bank=retrieval_bank,
        k=int(config.model.get('n', 8)),
        dtype=batch['aa'].dtype,
        device=batch['aa'].device,
    )
    batch['retrieved_cdr_aa'] = retrieved_cdr_aa
    batch['retrieved_template_mask'] = retrieved_template_mask
    batch['retrieved_template_count'] = retrieved_template_count
    return batch


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=str)
    parser.add_argument('--logdir', type=str, default='./logs')
    parser.add_argument('--debug', action='store_true', default=False)
    parser.add_argument('--device', type=str, default='cuda:7')
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--tag', type=str, default='')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--finetune', type=str, default=None)
    args = parser.parse_args()

    config, config_name = load_config(args.config)
    seed_all(config.train.seed)

    if args.debug:
        logger = get_logger('train', None)
        writer = BlackHole()
    else:
        if args.resume:
            log_dir = os.path.dirname(os.path.dirname(args.resume))
        else:
            log_dir = get_new_log_dir(args.logdir, prefix=config_name, tag=args.tag)
        ckpt_dir = os.path.join(log_dir, 'checkpoints')
        if not os.path.exists(ckpt_dir):
            os.makedirs(ckpt_dir)
        logger = get_logger('train', log_dir)
        writer = torch.utils.tensorboard.SummaryWriter(log_dir)
        tensorboard_trace_handler = torch.profiler.tensorboard_trace_handler(log_dir)
        if not os.path.exists(os.path.join(log_dir, os.path.basename(args.config))):
            shutil.copyfile(args.config, os.path.join(log_dir, os.path.basename(args.config)))
    logger.info(args)
    logger.info(config)

    logger.info('Loading dataset...')
    train_dataset = get_dataset(config.dataset.train)
    val_dataset = get_dataset(config.dataset.val)
    train_iterator = inf_iterator(DataLoader(
        train_dataset,
        batch_size=config.train.batch_size,
        collate_fn=PaddingCollate(),
        shuffle=True,
        num_workers=args.num_workers
    ))
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.train.batch_size,
        collate_fn=PaddingCollate(),
        shuffle=False,
        num_workers=args.num_workers,
    )
    logger.info('Train %d | Val %d' % (len(train_dataset), len(val_dataset)))

    retrieval_train_bank, retrieval_val_bank = _load_retrieval_banks_if_needed(config, logger)

    logger.info('Building model...')
    model = get_model(config.model).to(args.device)
    logger.info('Number of parameters: %d' % count_parameters(model))

    optimizer = get_optimizer(config.train.optimizer, model)
    scheduler = get_scheduler(config.train.scheduler, optimizer)
    optimizer.zero_grad()
    it_first = 1

    if args.resume is not None:
        ckpt_path = args.resume
        logger.info('Resuming from checkpoint: %s' % ckpt_path)
        ckpt = torch.load(ckpt_path, map_location=args.device)
        it_first = ckpt['iteration']
        model.load_state_dict(ckpt['model'])
        logger.info('Resuming optimizer states...')
        optimizer.load_state_dict(ckpt['optimizer'])
        logger.info('Resuming scheduler states...')
        scheduler.load_state_dict(ckpt['scheduler'])
    elif args.finetune is not None:
        ckpt_path = args.finetune
        logger.info('Finetuning from checkpoint: %s' % ckpt_path)
        ckpt = torch.load(ckpt_path, map_location=args.device)
        incompatible = model.load_state_dict(ckpt['model'], strict=False)
        logger.info('Loaded finetune checkpoint with %d missing and %d unexpected keys.' % (
            len(incompatible.missing_keys),
            len(incompatible.unexpected_keys),
        ))

    def train(it):
        time_start = current_milli_time()
        model.train()

        batch = recursive_to(next(train_iterator), args.device)
        batch = _attach_retrieval_tensors(batch, retrieval_train_bank, config)

        loss_dict = model(batch)
        loss = sum_weighted_losses(loss_dict, config.train.loss_weights)
        loss_dict['overall'] = loss
        time_forward_end = current_milli_time()

        loss.backward()
        orig_grad_norm = clip_grad_norm_(model.parameters(), config.train.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad()
        time_backward_end = current_milli_time()

        others = {
            'grad': orig_grad_norm,
            'lr': optimizer.param_groups[0]['lr'],
            'time_forward': (time_forward_end - time_start) / 1000,
            'time_backward': (time_backward_end - time_forward_end) / 1000,
        }
        if retrieval_train_bank is not None and 'retrieved_template_count' in batch:
            others['retrieved_templates'] = batch['retrieved_template_count'].float().mean()

        log_losses(loss_dict, it, 'train', logger, writer, others=others)

        if not torch.isfinite(loss):
            logger.error('NaN or Inf detected.')
            torch.save({
                'config': config,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'iteration': it,
                'batch': recursive_to(batch, 'cpu'),
            }, os.path.join(log_dir, 'checkpoint_nan_%d.pt' % it))
            raise KeyboardInterrupt()

    def validate(it):
        loss_tape = ValidationLossTape()
        with torch.no_grad():
            model.eval()
            for _, batch in enumerate(tqdm(val_loader, desc='Validate', dynamic_ncols=True)):
                batch = recursive_to(batch, args.device)
                batch = _attach_retrieval_tensors(batch, retrieval_val_bank, config)

                loss_dict = model(batch)
                loss = sum_weighted_losses(loss_dict, config.train.loss_weights)
                loss_dict['overall'] = loss

                others = {}
                if retrieval_val_bank is not None and 'retrieved_template_count' in batch:
                    others['retrieved_templates'] = batch['retrieved_template_count'].float().mean()
                loss_tape.update(loss_dict, 1, others=others)

        avg_loss = loss_tape.log(it, logger, writer, 'val')
        if config.train.scheduler.type == 'plateau':
            scheduler.step(avg_loss)
        else:
            scheduler.step()
        return avg_loss

    try:
        for it in range(it_first, config.train.max_iters + 1):
            train(it)
            if it % config.train.val_freq == 0:
                avg_val_loss = validate(it)
                if not args.debug:
                    ckpt_path = os.path.join(ckpt_dir, '%d.pt' % it)
                    torch.save({
                        'config': config,
                        'model': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(),
                        'iteration': it,
                        'avg_val_loss': avg_val_loss,
                    }, ckpt_path)
    except KeyboardInterrupt:
        logger.info('Terminating...')
