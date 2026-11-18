"""Discover completed RGB-D region models without importing training code."""
import json
from pathlib import Path


def model_record(checkpoint):
    checkpoint = Path(checkpoint).expanduser().resolve()
    model = checkpoint.parent.parent
    experiment = next((parent for parent in model.parents if (parent/'train.py').is_file()), None)
    if experiment is None or not checkpoint.is_file():
        raise ValueError('Model needs checkpoint and experiment/train.py')
    dataset = json.loads((model/'dataset.json').read_text())
    channels = dataset.get('channel_names', {})
    if len(channels) != 4 or list(channels.values())[:3] != ['R','G','B']:
        raise ValueError('Only RGB + depth four-channel models are supported')
    if dataset.get('regions_class_order') != [1,2,4]:
        raise ValueError('Need corner/outer edge/inner edge region order [1,2,4]')
    if not (model/'plans.json').is_file(): raise ValueError('Missing plans.json')
    return dict(checkpoint=str(checkpoint), experiment=str(experiment),
                label=f'{experiment.name} / {model.name.split("__")[0]} / {checkpoint.stem}')


def discover_models(folder):
    result = []
    for name in ('checkpoint_final.pth','checkpoint_best.pth'):
        for checkpoint in Path(folder).expanduser().rglob(name):
            if checkpoint.parent.name != 'fold_0': continue
            try: result.append(model_record(checkpoint))
            except (ValueError, OSError, KeyError, TypeError): continue
    return sorted(result, key=lambda record:record['label'])
