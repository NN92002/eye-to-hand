"""Run only inside fabric_perception's environment; never train or alter its outputs."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', required=True)
    parser.add_argument('--experiment', default='custom_rgbd_eight_finetune_20261110')
    parser.add_argument('--checkpoint')
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = Path(args.project).resolve()
    from fabric_models import model_record
    selected = model_record(args.checkpoint) if args.checkpoint else None
    experiment = Path(selected['experiment']) if selected else root/'experiments'/args.experiment
    os.environ['nnUNet_compile'] = 'false'
    sys.path.insert(0, str(experiment))
    # Custom trainer lookup follows the project's own test_model.py.
    spec = importlib.util.spec_from_file_location('fabric_inference_training_defs', experiment/'train.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    import numpy as np
    import torch
    import nnunetv2.inference.predict_from_raw_data as inference
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    trainers = {name: value for name, value in vars(module).items()
                if isinstance(value, type) and issubclass(value, nnUNetTrainer)}
    lookup = inference.recursive_find_trainer_class_by_name
    inference.recursive_find_trainer_class_by_name = lambda name: trainers[name] if name in trainers else lookup(name)
    models = [Path(selected['checkpoint'])] if selected else list((experiment/'nnUNet_results').glob('*/*/fold_0/checkpoint_final.pth'))
    if len(models) != 1:
        raise ValueError(f'Expected one final model, found {len(models)} in {experiment}')
    torch.set_num_threads(2)
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; set FABRIC_DEVICE=cpu for offline/slow inference')
    predictor = inference.nnUNetPredictor(tile_step_size=.5, use_gaussian=True, use_mirroring=True,
        perform_everything_on_device=args.device=='cuda', device=torch.device(args.device),
        verbose=False, verbose_preprocessing=False, allow_tqdm=False)
    predictor.initialize_from_trained_model_folder(str(models[0].parent.parent), [0], models[0].name)
    with np.load(args.input, allow_pickle=False) as frame:
        rgb = frame['rgb']; depth = frame['depth']
    if rgb.shape != (480,640,3) or depth.shape != (480,640):
        raise ValueError('Current model expects aligned 640x480 RGB and optical-Z depth')
    # Match prepare.py: metres, invalid/nonpositive depth -> zero.
    depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)
    if not np.any(depth > 0): raise ValueError('No valid depth pixels')
    data = np.concatenate((rgb.transpose(2,0,1).astype(np.float32), depth[None].astype(np.float32)))[:,None]
    _, probabilities = predictor.predict_single_npy_array(data, {'spacing':[1.,1.,1.]}, save_or_return_probabilities=True)
    probabilities = np.asarray(probabilities)[:,0]
    if probabilities.shape != (3,480,640) or not np.isfinite(probabilities).all():
        raise ValueError('Unexpected probability output')
    spec = importlib.util.spec_from_file_location('fabric_geometry', root/'geometry/geometry_eval.py')
    geometry = importlib.util.module_from_spec(spec); spec.loader.exec_module(geometry)
    result = geometry.extract_geometry(probabilities, threshold=.6, min_area=3)
    result['model'] = str(models[0]); result['threshold'] = .6
    Path(args.output).write_text(json.dumps(result, default=lambda value: value.item() if isinstance(value, np.generic) else value.tolist()))

if __name__ == '__main__': main()
