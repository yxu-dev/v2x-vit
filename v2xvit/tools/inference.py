import argparse
import os
import time

import torch
import open3d as o3d
from torch.utils.data import DataLoader

import v2xvit.hypes_yaml.yaml_utils as yaml_utils
from v2xvit.tools import train_utils, infrence_utils
from v2xvit.tools.quantization.quantize_model import (
    MULTI_SCOPE_CHOICES,
    SINGLE_SCOPE_CHOICES,
    apply_w8a8_fake_quant,
    list_quantizable_modules,
    module_set_sha256,
    normalize_scopes,
)
from v2xvit.data_utils.datasets import build_dataset
from v2xvit.visualization import vis_utils
from v2xvit.utils import eval_utils


def test_parser():
    parser = argparse.ArgumentParser(description="synthetic data generation")
    parser.add_argument('--model_dir', type=str, required=True,
                        help='Continued training path')
    parser.add_argument('--output_dir', type=str, default=None,
                        help='evaluation output directory; defaults to model_dir')
    parser.add_argument('--fusion_method', required=True, type=str,
                        default='late',
                        help='late, early or intermediate')
    parser.add_argument('--show_vis', action='store_true',
                        help='whether to show image visualization result')
    parser.add_argument('--show_sequence', action='store_true',
                        help='whether to show video visualization result.'
                             'it can note be set true with show_vis together ')
    parser.add_argument('--save_vis', action='store_true',
                        help='whether to save visualization result')
    parser.add_argument('--save_npy', action='store_true',
                        help='whether to save prediction and gt result'
                             'in npy file')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='maximum number of samples to evaluate; '
                             'useful for smoke tests')
    parser.add_argument('--quant_mode', type=str, default='none',
                        choices=['none', 'w8a8_fake'],
                        help='none or w8a8_fake')
    quant_scope_group = parser.add_mutually_exclusive_group()
    quant_scope_group.add_argument(
        '--quant_scope', type=str, default=None,
        choices=SINGLE_SCOPE_CHOICES,
        help='single module scope for fake quant (legacy-compatible)')
    quant_scope_group.add_argument(
        '--quant_scopes', type=str, nargs='+', default=None,
        choices=MULTI_SCOPE_CHOICES,
        help='one or more base scopes; selected modules are the set union')
    parser.add_argument('--print_quant_modules', action='store_true',
                        help='print quantizable/selected modules and exit')
    opt = parser.parse_args()
    try:
        normalize_scopes(scope=opt.quant_scope, scopes=opt.quant_scopes)
    except ValueError as exc:
        parser.error(str(exc))
    return opt


def _scope_components(opt):
    return normalize_scopes(scope=opt.quant_scope, scopes=opt.quant_scopes)


def _print_quant_modules(model, scope_components):
    rows = list_quantizable_modules(model, scopes=scope_components)
    print('[Quant] quantizable module list:')
    for row in rows:
        marker = '[x]' if row['selected'] else '[ ]'
        print(f"{marker} {row['name']} ({row['type']})")
    selected_names = sorted(
        row['name'] for row in rows if row['selected'])
    selected_count = len(selected_names)
    print('[Quant] scope_components: {}'.format(
        ','.join(scope_components)))
    print('[Quant] num_quantized: {}'.format(selected_count))
    print('[Quant] module_set_sha256: {}'.format(
        module_set_sha256(selected_names)))
    print(f"[Quant] selected {selected_count} / {len(rows)} modules "
          f"for scopes={','.join(scope_components)}")


def _apply_quantization(model, opt):
    scope_components = _scope_components(opt)
    if opt.print_quant_modules:
        _print_quant_modules(model, scope_components)
        return True

    if opt.quant_mode == 'w8a8_fake':
        report = apply_w8a8_fake_quant(
            model,
            scopes=scope_components,
            weight_bits=8,
            activation_bits=8,
        )
        print('[Quant] W8A8 fake quant report:')
        print(report)
        if report['num_quantized'] == 0:
            raise RuntimeError(
                f"quant_scopes={scope_components} selected 0 modules. "
                "Check module names and SCOPE_PATTERNS."
            )
    return False


def main():
    opt = test_parser()
    assert opt.fusion_method in ['late', 'early', 'intermediate']
    assert not (opt.show_vis and opt.show_sequence), \
        'you can only visualize ' \
        'the results in single ' \
        'image mode or video mode'

    hypes = yaml_utils.load_yaml(None, opt)
    output_dir = opt.output_dir or opt.model_dir
    os.makedirs(output_dir, exist_ok=True)

    print('Creating Model')
    model = train_utils.create_model(hypes)
    # we assume gpu is necessary
    if torch.cuda.is_available():
        model.cuda()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print('Loading Model from checkpoint')
    saved_path = opt.model_dir
    _, model = train_utils.load_saved_model(saved_path, model)
    if _apply_quantization(model, opt):
        return
    model.eval()

    print('Dataset Building')
    opencood_dataset = build_dataset(hypes, visualize=True, train=False)
    data_loader = DataLoader(opencood_dataset,
                             batch_size=1,
                             num_workers=10,
                             collate_fn=opencood_dataset.collate_batch_test,
                             shuffle=False,
                             pin_memory=False,
                             drop_last=False)

    # Create the dictionary for evaluation
    result_stat = {0.3: {'tp': [], 'fp': [], 'gt': 0},
                   0.5: {'tp': [], 'fp': [], 'gt': 0},
                   0.7: {'tp': [], 'fp': [], 'gt': 0}}

    if opt.show_sequence:
        vis = o3d.visualization.Visualizer()
        vis.create_window()

        vis.get_render_option().background_color = [0.05, 0.05, 0.05]
        vis.get_render_option().point_size = 1.0
        vis.get_render_option().show_coordinate_frame = True

        # used to visualize lidar points
        vis_pcd = o3d.geometry.PointCloud()
        # used to visualize object bounding box, maximum 50
        vis_aabbs_gt = []
        vis_aabbs_pred = []
        for _ in range(50):
            vis_aabbs_gt.append(o3d.geometry.LineSet())
            vis_aabbs_pred.append(o3d.geometry.LineSet())

    for i, batch_data in enumerate(data_loader):
        if opt.max_samples is not None and i >= opt.max_samples:
            print(f"Reached max_samples={opt.max_samples}; stopping early.")
            break
        print(i)
        with torch.no_grad():
            torch.cuda.synchronize()
            batch_data = train_utils.to_device(batch_data, device)
            if opt.fusion_method == 'late':
                pred_box_tensor, pred_score, gt_box_tensor = \
                    infrence_utils.inference_late_fusion(batch_data,
                                                         model,
                                                         opencood_dataset)
            elif opt.fusion_method == 'early':
                pred_box_tensor, pred_score, gt_box_tensor = \
                    infrence_utils.inference_early_fusion(batch_data,
                                                          model,
                                                          opencood_dataset)
            elif opt.fusion_method == 'intermediate':
                pred_box_tensor, pred_score, gt_box_tensor = \
                    infrence_utils.inference_intermediate_fusion(batch_data,
                                                                 model,
                                                                 opencood_dataset)
            else:
                raise NotImplementedError('Only early, late and intermediate'
                                          'fusion is supported.')
            eval_utils.caluclate_tp_fp(pred_box_tensor,
                                       pred_score,
                                       gt_box_tensor,
                                       result_stat,
                                       0.3)
            eval_utils.caluclate_tp_fp(pred_box_tensor,
                                       pred_score,
                                       gt_box_tensor,
                                       result_stat,
                                       0.5)
            eval_utils.caluclate_tp_fp(pred_box_tensor,
                                       pred_score,
                                       gt_box_tensor,
                                       result_stat,
                                       0.7)
            if opt.save_npy:
                npy_save_path = os.path.join(output_dir, 'npy')
                if not os.path.exists(npy_save_path):
                    os.makedirs(npy_save_path)
                infrence_utils.save_prediction_gt(pred_box_tensor,
                                                  gt_box_tensor,
                                                  batch_data['ego'][
                                                      'origin_lidar'][0],
                                                  i,
                                                  npy_save_path)

            if opt.show_vis or opt.save_vis:
                vis_save_path = ''
                if opt.save_vis:
                    vis_save_path = os.path.join(output_dir, 'vis')
                    if not os.path.exists(vis_save_path):
                        os.makedirs(vis_save_path)
                    vis_save_path = os.path.join(vis_save_path, '%05d.png' % i)

                opencood_dataset.visualize_result(pred_box_tensor,
                                                  gt_box_tensor,
                                                  batch_data['ego'][
                                                      'origin_lidar'][0],
                                                  opt.show_vis,
                                                  vis_save_path,
                                                  dataset=opencood_dataset)

            if opt.show_sequence:
                pcd, pred_o3d_box, gt_o3d_box = \
                    vis_utils.visualize_inference_sample_dataloader(
                        pred_box_tensor,
                        gt_box_tensor,
                        batch_data['ego']['origin_lidar'][0],
                        vis_pcd,
                        mode='constant'
                    )
                if i == 0:
                    vis.add_geometry(pcd)
                    vis_utils.linset_assign_list(vis,
                                                 vis_aabbs_pred,
                                                 pred_o3d_box,
                                                 update_mode='add')

                    vis_utils.linset_assign_list(vis,
                                                 vis_aabbs_gt,
                                                 gt_o3d_box,
                                                 update_mode='add')

                vis_utils.linset_assign_list(vis,
                                             vis_aabbs_pred,
                                             pred_o3d_box)
                vis_utils.linset_assign_list(vis,
                                             vis_aabbs_gt,
                                             gt_o3d_box)
                vis.update_geometry(pcd)
                vis.poll_events()
                vis.update_renderer()
                time.sleep(0.001)

    eval_utils.eval_final_results(result_stat,
                                  output_dir)
    if opt.show_sequence:
        vis.destroy_window()


if __name__ == '__main__':
    main()
