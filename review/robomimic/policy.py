"""Load the deployed EMA Diffusion Policy, early features, and its crop interface."""
import json
import torch
from review.features import ResNetLayer1Features


def load_policy(checkpoint, device='cuda:0'):
    from robomimic.utils import file_utils as FileUtils
    policy, package = FileUtils.policy_from_checkpoint(
        ckpt_path=str(checkpoint), device=torch.device(device), verbose=False)
    if package['algo_name'] != 'diffusion_policy':
        raise ValueError('this runner expects a robomimic Diffusion Policy checkpoint')
    config = json.loads(package['config']) if isinstance(package['config'], str) else package['config']
    if config['observation']['modalities']['obs']['rgb'] != ['agentview_image']:
        raise ValueError('expected the paper single-agentview image policy')
    algo = policy.policy
    if algo.ema is None:
        raise ValueError('checkpoint must contain the deployed EMA policy')
    model = algo.ema.averaged_model
    model.eval().requires_grad_(False)
    algo.nets.eval().requires_grad_(False)
    encoder = model['policy']['obs_encoder']
    image_module = dict(encoder.named_modules())['nets.obs.obs_nets.agentview_image']
    obs = encoder.nets['obs']
    randomizers = obs.obs_randomizers['agentview_image']
    if len(randomizers) != 1:
        raise ValueError('expected exactly one image CropRandomizer')
    cropper = randomizers[0]
    if (tuple(cropper.input_shape) != (3, 84, 84) or cropper.crop_height != 76
            or cropper.crop_width != 76 or cropper.pos_enc):
        raise ValueError('checkpoint uses a different input geometry')
    features = ResNetLayer1Features(image_module).to(device)
    return policy, package, features, cropper, image_module
