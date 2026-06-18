import argparse
import copy
import csv
import json
import os

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from diffab.datasets import get_dataset
from diffab.models import get_model
from diffab.modules.common.geometry import reconstruct_backbone_partially
from diffab.modules.common.so3 import so3vec_to_rotation
from diffab.utils.data import *
from diffab.utils.inference import *
from diffab.utils.misc import *
from diffab.utils.protein import constants
from diffab.utils.protein.writers import save_pdb
from diffab.utils.train import recursive_to
from diffab.utils.transforms import *


def create_data_variants(config, structure_factory):
    structure = structure_factory()
    structure_id = structure['id']

    data_variants = []
    if config.mode == 'single_cdr':
        cdrs = sorted(list(set(find_cdrs(structure)).intersection(config.sampling.cdrs)))
        for cdr_name in cdrs:
            transform = Compose([
                MaskSingleCDR(cdr_name, augmentation=False),
                MergeChains(),
            ])
            data_var = transform(structure_factory())
            residue_first, residue_last = get_residue_first_last(data_var)
            data_variants.append({
                'data': data_var,
                'query_id': structure_id,
                'name': f'{structure_id}-{cdr_name}',
                'tag': f'{cdr_name}',
                'cdr': cdr_name,
                'residue_first': residue_first,
                'residue_last': residue_last,
            })
    elif config.mode == 'multiple_cdrs':
        cdrs = sorted(list(set(find_cdrs(structure)).intersection(config.sampling.cdrs)))
        transform = Compose([
            MaskMultipleCDRs(selection=cdrs, augmentation=False),
            MergeChains(),
        ])
        data_var = transform(structure_factory())
        data_variants.append({
            'data': data_var,
            'query_id': structure_id,
            'name': f'{structure_id}-MultipleCDRs',
            'tag': 'MultipleCDRs',
            'cdrs': cdrs,
            'residue_first': None,
            'residue_last': None,
        })
    elif config.mode == 'full':
        transform = Compose([
            MaskAntibody(),
            MergeChains(),
        ])
        data_var = transform(structure_factory())
        data_variants.append({
            'data': data_var,
            'query_id': structure_id,
            'name': f'{structure_id}-Full',
            'tag': 'Full',
            'residue_first': None,
            'residue_last': None,
        })
    elif config.mode == 'abopt':
        cdrs = sorted(list(set(find_cdrs(structure)).intersection(config.sampling.cdrs)))
        for cdr_name in cdrs:
            transform = Compose([
                MaskSingleCDR(cdr_name, augmentation=False),
                MergeChains(),
            ])
            data_var = transform(structure_factory())
            residue_first, residue_last = get_residue_first_last(data_var)
            for opt_step in config.sampling.optimize_steps:
                data_variants.append({
                    'data': data_var,
                    'query_id': structure_id,
                    'name': f'{structure_id}-{cdr_name}-O{opt_step}',
                    'tag': f'{cdr_name}-O{opt_step}',
                    'cdr': cdr_name,
                    'opt_step': opt_step,
                    'residue_first': residue_first,
                    'residue_last': residue_last,
                })
    else:
        raise ValueError(f'Unknown mode: {config.mode}.')
    return data_variants


def load_retrieval_bank(path, topk=8):
    if path.endswith('.json'):
        with open(path, 'r', encoding='utf-8') as f:
            rows = json.load(f)
        bank = {}
        for qid, value in rows.items():
            if isinstance(value, dict) and 'hits' in value:
                hits = [hit['hit_h3'] for hit in value.get('hits', [])]
            else:
                hits = list(value)
            bank[qid] = hits[:topk]
        return bank
    else:
        delimiter = '\t' if path.endswith('.tsv') else ','
        with open(path, 'r', encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f, delimiter=delimiter))

    bank = {}
    for row in rows:
        qid = row['query_id']
        hits = []
        for i in range(1, topk + 1):
            seq = (row.get(f'hit{i}_cdrh3', '') or '').strip()
            if seq:
                hits.append(seq)
        bank[qid] = hits
    return bank


def aa_seq_to_indices(seq):
    unk_id = int(constants.AA.UNK)
    return [constants.ressymb_to_resindex.get(ch, unk_id) for ch in seq]


def build_retrieved_cdr_tensor(query_ids, generate_flag, retrieval_bank, k, dtype, device):
    pad_id = 21
    N, L = generate_flag.shape
    retrieved = torch.full((N, k, L), pad_id, dtype=dtype, device=device)
    valid_mask = torch.zeros((N, k), dtype=torch.bool, device=device)

    for b, qid in enumerate(query_ids):
        pos = torch.nonzero(generate_flag[b], as_tuple=False).flatten()
        target_len = pos.numel()
        if target_len == 0:
            continue

        slot = 0
        for h3 in retrieval_bank.get(qid, []):
            if len(h3) != target_len:
                continue

            aa_idx = torch.tensor(aa_seq_to_indices(h3), dtype=dtype, device=device)
            retrieved[b, slot, pos] = aa_idx
            valid_mask[b, slot] = True
            slot += 1
            if slot == k:
                break

    return retrieved, valid_mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('index', type=int)
    parser.add_argument('-c', '--config', type=str, default='./configs/test/codesign_single.yml')
    parser.add_argument('-m', '--model', type =str, default='')
    parser.add_argument('-o', '--out_root', type=str, default='./results')
    parser.add_argument('-t', '--tag', type=str, default='')
    parser.add_argument('-s', '--seed', type=int, default=None)
    parser.add_argument('-d', '--device', type=str, default='cuda:6')
    parser.add_argument('-b', '--batch_size', type=int, default=16)
    parser.add_argument('-cdr', '--cdr_type', type=str)
    parser.add_argument('-n', '--n', type=int, default= 8)
    parser.add_argument('--retrieval_path', type=str, default='')
    args = parser.parse_args()
    # Load configs
    config, config_name = load_config(args.config)
    seed_all(args.seed if args.seed is not None else config.sampling.seed)

    # Testset
    dataset = get_dataset(config.dataset.test)
    get_structure = lambda: dataset[args.index]
    print(len(dataset))
    # Logging
    structure_ = get_structure()
    structure_id = structure_['id']
    tag_postfix = '_%s' % args.tag if args.tag else ''
    log_dir = get_new_log_dir(os.path.join(args.out_root, config_name + tag_postfix),
                              prefix='%04d_%s' % (args.index, structure_['id']))
    logger = get_logger('sample', log_dir)
    logger.info('Data ID: %s' % structure_['id'])
    data_native = MergeChains()(structure_)
    save_pdb(data_native, os.path.join(log_dir, 'reference.pdb'))

    # Load checkpoint and model
    if args.model != "":
        config.model.checkpoint = args.model
    logger.info('Loading model config and checkpoints: %s' % (config.model.checkpoint))
    ckpt = torch.load(config.model.checkpoint, map_location='cpu', weights_only= False)
    cfg_ckpt = ckpt['config']
    if not hasattr(cfg_ckpt.model, 'cdr_type'):
        cfg_ckpt.model.cdr_type = 'random'
    if not hasattr(cfg_ckpt.model, 'use_gate'):
        cfg_ckpt.model.use_gate = any(k.startswith('gate.') for k in ckpt['model'].keys())
    cfg_ckpt.model.n = args.n
    print(cfg_ckpt.model)
    model = get_model(cfg_ckpt.model).to(args.device)
    lsd = model.load_state_dict(ckpt['model'])
    logger.info(str(lsd))

    retrieval_bank = None
    if args.cdr_type == 'retrieval':
        if not args.retrieval_path:
            raise ValueError('--retrieval_path is required when --cdr_type retrieval')
        retrieval_bank = load_retrieval_bank(args.retrieval_path, topk=args.n)
        logger.info('Loaded retrieval bank: %s (%d queries)' % (args.retrieval_path, len(retrieval_bank)))

    # Make data variants
    data_variants = create_data_variants(
        config=config,
        structure_factory=get_structure,
    )

    # Save metadata
    metadata = {
        'identifier': structure_id,
        'index': args.index,
        'config': args.config,
        'items': [{kk: vv for kk, vv in var.items() if kk != 'data'} for var in data_variants],
    }
    with open(os.path.join(log_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)

    # Start sampling
    collate_fn = PaddingCollate(eight=False)
    inference_tfm = [PatchAroundAnchor(), ]
    if 'abopt' not in config.mode:  # Don't remove native CDR in optimization mode
        inference_tfm.append(RemoveNative(
            remove_structure=config.sampling.sample_structure,
            remove_sequence=config.sampling.sample_sequence,
        ))
    inference_tfm = Compose(inference_tfm)

    for variant in data_variants:
        os.makedirs(os.path.join(log_dir, variant['tag']), exist_ok=True)
        logger.info(f"Start sampling for: {variant['tag']}")

        save_pdb(data_native, os.path.join(log_dir, variant['tag'], 'REF1.pdb'))  # w/  OpenMM minimization

        data_cropped = inference_tfm(
            copy.deepcopy(variant['data'])
        )
        data_cropped['query_id'] = variant['query_id']
        data_list_repeat = [data_cropped] * config.sampling.num_samples
        loader = DataLoader(data_list_repeat, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

        count = 0
        for batch in tqdm(loader, desc=variant['name'], dynamic_ncols=True):
            torch.set_grad_enabled(False)
            model.eval()
            batch = recursive_to(batch, args.device)

            if args.cdr_type == 'retrieval':
                if config.mode != 'single_cdr' or variant.get('cdr') != 'H_CDR3':
                    raise ValueError('retrieval currently only supports single_cdr mode with H_CDR3')
                batch['retrieved_cdr_aa'], batch['retrieved_template_mask'] = build_retrieved_cdr_tensor(
                    query_ids=batch['query_id'],
                    generate_flag=batch['generate_flag'],
                    retrieval_bank=retrieval_bank,
                    k=args.n,
                    dtype=batch['aa'].dtype,
                    device=batch['aa'].device,
                )
            
            if 'abopt' in config.mode:
                # Antibody optimization starting from native
                if args.cdr_type == "base":
                    traj_batch = model.sample(batch, sample_opt={
                        'pbar': True,
                        'sample_structure': config.sampling.sample_structure,
                        'sample_sequence': config.sampling.sample_sequence,
                    })
                else:
                    traj_batch = model.optimize(batch, opt_step=variant['opt_step'], optimize_opt={
                        'pbar': True,
                        'sample_structure': config.sampling.sample_structure,
                        'sample_sequence': config.sampling.sample_sequence,
                    },
                    cdr_type = args.cdr_type)
            else:
                
                # De novo design
                if args.cdr_type == "base":
                    traj_batch = model.sample(batch, sample_opt={
                        'pbar': True,
                        'sample_structure': config.sampling.sample_structure,
                        'sample_sequence': config.sampling.sample_sequence,
                    })
                else:
                   
                    traj_batch = model.sample(batch, sample_opt={
                        'pbar': True,
                        'sample_structure': config.sampling.sample_structure,
                        'sample_sequence': config.sampling.sample_sequence,
                    },
                    cdr_type = args.cdr_type)

            aa_new = traj_batch[0][2]  # 0: Last sampling step. 2: Amino acid.
            pos_atom_new, mask_atom_new = reconstruct_backbone_partially(
                pos_ctx=batch['pos_heavyatom'],
                R_new=so3vec_to_rotation(traj_batch[0][0]),
                t_new=traj_batch[0][1],
                aa=aa_new,
                chain_nb=batch['chain_nb'],
                res_nb=batch['res_nb'],
                mask_atoms=batch['mask_heavyatom'],
                mask_recons=batch['generate_flag'],
            )
            aa_new = aa_new.cpu()
            pos_atom_new = pos_atom_new.cpu()
            mask_atom_new = mask_atom_new.cpu()

            for i in range(aa_new.size(0)):
                data_tmpl = variant['data']
                aa = apply_patch_to_tensor(data_tmpl['aa'], aa_new[i], data_cropped['patch_idx'])
                mask_ha = apply_patch_to_tensor(data_tmpl['mask_heavyatom'], mask_atom_new[i],
                                                data_cropped['patch_idx'])
                pos_ha = (
                    apply_patch_to_tensor(
                        data_tmpl['pos_heavyatom'],
                        pos_atom_new[i] + batch['origin'][i].view(1, 1, 3).cpu(),
                        data_cropped['patch_idx']
                    )
                )

                save_path = os.path.join(log_dir, variant['tag'], '%04d.pdb' % (count,))
                save_pdb({
                    'chain_nb': data_tmpl['chain_nb'],
                    'chain_id': data_tmpl['chain_id'],
                    'resseq': data_tmpl['resseq'],
                    'icode': data_tmpl['icode'],
                    # Generated
                    'aa': aa,
                    'mask_heavyatom': mask_ha,
                    'pos_heavyatom': pos_ha,
                }, path=save_path)
                # save_pdb({
                #     'chain_nb': data_cropped['chain_nb'],
                #     'chain_id': data_cropped['chain_id'],
                #     'resseq': data_cropped['resseq'],
                #     'icode': data_cropped['icode'],
                #     # Generated
                #     'aa': aa_new[i],
                #     'mask_heavyatom': mask_atom_new[i],
                #     'pos_heavyatom': pos_atom_new[i] + batch['origin'][i].view(1, 1, 3).cpu(),
                # }, path=os.path.join(log_dir, variant['tag'], '%04d_patch.pdb' % (count, )))
                count += 1

        logger.info('Finished.\n')


if __name__ == '__main__':
    
    main()
