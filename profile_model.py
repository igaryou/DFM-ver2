"""Profile DFM's production Cityscapes inference on the first benchmark batch."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'src'))


def labels(name, kind):
    result = {}
    for prefix, component in (
        ('source', 'Source Generator'), ('model.image_encoder', 'Image Encoder'),
        ('model.mask_encoder', 'State Encoder'), ('model.state_encoder', 'State Encoder'),
        ('model.fusion_projection', 'Feature Fusion'), ('Feature Fusion', 'Feature Fusion'),
        ('model.unet.embed_', 'Time Embedding'), ('model.unet.out', 'Output Head'),
        ('model.classifier', 'Output Head'), ('model.unet', 'U-Net'),
        ('model.segformer_encoder', 'SegFormer Encoder'),
        ('model.decode_', 'SegFormer Decoder'),
        ('Prior', 'Prior and Sampling'), ('Sampling', 'Sampling'),
        ('Flow Map', 'Flow Map'), ('Postprocessing', 'Postprocessing'),
        ('Image Conditioning', 'Image Conditioning'),
    ):
        if name.startswith(prefix):
            result['component'] = component
            break
    match = re.search(r'\.(down_blocks|up_blocks|downsamples|upsamples)\.(\d+)', name)
    if match:
        phase, index = match.groups()
        human = {'down_blocks': 'Encoder', 'up_blocks': 'Decoder',
                 'downsamples': 'Downsampling', 'upsamples': 'Upsampling'}[phase]
        model_branch = name[:match.start()]
        result['stage'] = f'{model_branch} / {human} {index}'
    elif '.middle.' in name:
        result['stage'] = name.split('.middle.')[0] + ' / Bottleneck'
    elif name in ('Skip Concatenation', 'Upsample Interpolation', 'Feature Fusion'):
        result['stage'] = name
    else:
        match = re.search(r'\.(layers|stages|block)\.(\d+)', name)
        if match:
            result['stage'] = name[:match.end()]
    return result


def main():
    import torch
    from torch.utils.data import DataLoader, Subset
    import inference
    from checkpoint import _without_module_prefix, validate_cfg_checkpoint
    from config import load_config
    from dataset import build_dataset
    from evaluation.detailed_profile import arguments, configure_runtime, precision, run_profile
    from evaluation.detailed_profile_labels import add_block_label, under, within
    from model_factory import build_models
    from scripts.benchmark_segmentation import make_infer
    from utils import resolve_device, seed_everything

    args = arguments(__doc__, dfm=True)
    config = load_config(args.config)
    data, evaluation = config['dataset'], config['evaluation']
    if (data['name'] != 'cityscapes' or evaluation['original_resolution']
            or tuple(data['image_size']) != (args.height, args.width)):
        raise SystemExit('Use a fixed-resolution Cityscapes config matching --height/--width')
    device = resolve_device(args.device)
    args.device = str(device)
    if device.type == 'cuda':
        torch.cuda.set_device(torch.cuda.current_device() if device.index is None else device)
    seed_everything(args.seed, args.deterministic)
    configure_runtime(args)
    runtime = config['runtime']
    dtype = precision(args, runtime['amp_dtype'] if runtime['amp'] and device.type == 'cuda' else 'fp32')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    validate_cfg_checkpoint(checkpoint, config, args.checkpoint)
    model, source = build_models(config, device)
    model.load_state_dict(_without_module_prefix(checkpoint['model']), strict=config['checkpoint']['strict_model'])
    model.eval()
    modules = {'model': model}
    if source is not None:
        source.load_state_dict(_without_module_prefix(checkpoint['source_model']),
                               strict=config['checkpoint']['strict_model'])
        modules['source'] = source.eval()
    del checkpoint
    dataset = build_dataset(config, evaluation['split'], augment=False)
    size = evaluation['random_subset_size']
    if size is not None:
        if not 0 < size <= len(dataset):
            raise ValueError('Invalid evaluation.random_subset_size')
        rng = torch.Generator().manual_seed(evaluation['random_subset_seed'])
        dataset = Subset(dataset, torch.randperm(len(dataset), generator=rng)[:size].tolist())
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=data['num_workers'], pin_memory=data['pin_memory'])
    image, _ = next(iter(loader))
    if image.shape[0] != args.batch_size or tuple(image.shape[-2:]) != (args.height, args.width):
        raise ValueError('The first batch must match the requested batch size and resolution')
    image = image.to(device)
    infer = make_infer(model, source, image, config, args.nfe)
    functions = [
        (inference, 'sample_prior', 'Prior'),
        (inference, 'flow_map', 'Flow Map'),
        (inference, 'resize_continuous', 'Postprocessing Resize'),
        (inference, 'state_to_prediction', 'Postprocessing Labels'),
        (model, 'encode_image', 'Image Conditioning'),
        (model, 'unconditional_image_feature', 'Image Conditioning Unconditional'),
        (model, 'forward_logits_with_image_feat', 'Endpoint Step'),
        (torch, 'cat', 'Skip Concatenation', within('model.unet')),
        (torch.nn.functional, 'interpolate', 'Upsample Interpolation', within('model.unet')),
    ]
    for attr in ('randn_like', 'randn', 'rand', 'randint', 'multinomial', '_standard_gamma'):
        functions.append((torch, attr, f'Sampling {attr}', under('Prior')))
    run_profile(args, 'DFM', infer, modules, functions, add_block_label(labels),
                dict(config=str(args.config.resolve()), checkpoint=str(args.checkpoint.resolve()),
                     model=type(model).__name__, precision=dtype, nfe=args.nfe,
                     split=evaluation['split'], num_samples=evaluation['num_samples'],
                     aggregation=evaluation['aggregation'], cfg=evaluation['cfg'],
                     model_config=config['model'], source_config=config['source'],
                     phase_notes='Prior once per sample; endpoint per step (twice with CFG); '
                                 'conditional image features reused across CFG steps. '
                                 'Direct functional fusion appears in Endpoint Step and operator CSV. '
                                 'Resize and label scopes reflect actual production calls.'))


if __name__ == '__main__':
    main()
