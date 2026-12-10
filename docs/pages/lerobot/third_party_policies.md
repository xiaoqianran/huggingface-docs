# Third-Party Policies

The LeRobot ecosystem extends beyond its natively supported policies. Thanks to LeRobot's plugin architecture, the community has built policy integrations, from imitation learning policies to world action models. This page showcases community-maintained policies you can use for training, evaluation, and deployment.

> [!IMPORTANT]
> These projects are developed and maintained by third parties. Please refer to each repository for installation instructions, checkpoints, and support.

Drop-in plugins are auto-discovered by package name: LeRobot imports any installed package prefixed with `lerobot_policy_`. Once installed, reference the `type` the plugin registers (see its README, it may differ from the package name) directly from any LeRobot command:

```bash
pip install lerobot_policy_<name>

lerobot-train \
    --policy.type=<policy_name> \
    --dataset.repo_id=${HF_USER}/my-dataset \
    --policy.push_to_hub=false
```

  
    
    
  
  
    ProjectDescription
  
  
    
      lerobot_policy_ditflow
      Diffusion Transformer policy with a flow-matching objective. See the example project.
    
    
      lerobot-policy-act-smooth
      ACT extended with prefix conditioning and asynchronous inference, removing discontinuities and stalls between action chunks. See the blog post.
    
    
      lerobot-policy-openvla-oft
      Port of OpenVLA-OFT, with the authors' LIBERO checkpoints converted for lerobot-eval and LoRA fine-tuning.
    
    
      lerobot-policy-turbovla-so101
      Port of TurboVLA, tested end to end on a real SO-101 arm, with SO-101 checkpoints. Available on PyPI.
    
    
      lerobot-policy-tadpole
      AMP Tadpole, a small (6.5M parameters) vision-language-action model for a six-joint arm, with a LeRobot checkpoint.
    
    
      lerobot_policy_segowam
      SeGo-WAM world action model built on Wan2.2-TI2V-5B, conditioning actions on semantic and depth latents instead of RGB. Takes three aligned RGB-D cameras, with a RoboTwin checkpoint.
    
  

## Contributing

Built your own LeRobot policy? The plugin system makes it straightforward to add new policies. Check out the [Adding a Policy](./bring_your_own_policies) guide to get started, and share your project with the community!

### OMX
https://huggingface.co/docs/lerobot/v0.7.1/omx.md
