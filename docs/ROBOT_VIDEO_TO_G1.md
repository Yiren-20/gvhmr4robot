# Robot Video to G1

This note summarizes a practical path for using GVHMR on a robot video, especially when the subject is a G1 humanoid instead of a human.

## Recommendation

Use both videos together:

- `video_9.mp4`: the original RGB video for feature extraction and downstream inference.
- `g1_mask.mp4`: the mask video for bounding-box extraction when YOLO cannot detect the robot as a human.

The demo script now supports:

```bash
python tools/demo/demo.py \
  --video /path/to/video_9.mp4 \
  --video_mask /path/to/g1_mask.mp4 \
  -s
```

If the camera is moving, remove `-s`.

If you have a robot-specific 2D keypoint detector, you can bypass ViTPose and optionally bypass HMR2 features:

```bash
python tools/demo/demo.py \
  --video /path/to/video_9.mp4 \
  --kp2d_path /path/to/robot_kp2d.npy \
  --skip_vitfeat \
  -s
```

The external keypoints must have shape `(L, 17, 3)` and should follow a COCO17-like semantic layout as closely as possible.

## Why the mask video helps

GVHMR does not directly start from "world motion". Its demo pipeline first needs:

1. a tracked bounding box,
2. 2D human keypoints,
3. HMR2 image features.

For a robot video, the first failure is often the detector/tracker, because it assumes the target is a person. The mask video is the easiest way to bypass that first bottleneck.

This does **not** remove the human-prior issue in ViTPose/HMR2/GVHMR, but it gives the pipeline a much better chance to stay locked on the robot.

An even better option is to replace the human-specific front-end completely:

- provide external robot keypoints through `--kp2d_path`,
- derive bbox from those keypoints,
- disable HMR2 image features with `--skip_vitfeat` if they hurt more than they help.

## Which route is better

### Route A: robot video -> SMPL motion -> retarget to G1

This is the best bootstrap route when you have little robot-specific data.

Pros:

- Reuses GVHMR and existing human priors immediately.
- Good for coarse locomotion, root motion, timing, and motion phase.
- Good starting point for generating pseudo labels.

Cons:

- SMPL limbs and G1 links do not match exactly.
- Foot contact, knee behavior, arm swing, and torso proportions can be biased toward human motion.
- Output is a useful teacher signal, not ground truth robot motion.

### Route B: robot video -> directly align to G1 -> export training data

This is the better long-term route, but not the easiest first step.

Pros:

- The representation matches the robot directly.
- No human-body mismatch during retargeting.
- Better for control-oriented supervision.

Cons:

- You need a G1 kinematic prior, keypoint definition, or robot-specific pose estimator.
- Harder to bootstrap from only a few videos.
- Usually needs synthetic data, rendered supervision, or manual correspondences.

## Suggested overall strategy

Use a hybrid strategy:

1. Start with Route A as the bootstrap.
2. Convert SMPL motion into a G1 motion representation with IK and constraints.
3. Use the resulting pseudo-labeled G1 trajectories to help build Route B later.

In practice:

- Short term: `video + mask -> GVHMR/SMPLX -> retarget to G1`.
- Mid term: `video -> robot keypoints or robot mesh fitting -> G1`.
- Long term: train a robot-specific front-end that no longer depends on a human detector/pose prior.

## What to save as G1-trainable data

For each frame, prefer saving:

- root position `(x, y, z)`
- root orientation `(quat or 6D rotation)`
- G1 joint angles `q`
- joint velocities `dq`
- root linear/angular velocities
- foot-contact labels
- a confidence score for the frame or sequence

Useful extra metadata:

- fps
- camera type (`static` or `moving`)
- sequence id
- clip start/end
- retarget loss
- foot-slip score

## From SMPL to G1

After GVHMR produces SMPL/SMPLX motion, retarget with a constrained optimizer:

1. Map a subset of SMPL joints to G1 semantic joints.
2. Solve inverse kinematics on the G1 kinematic tree.
3. Enforce joint limits.
4. Add foot-contact and foot-slip penalties.
5. Smooth joint trajectories in time.
6. Reject clips with high retarget error.

The most important outputs for locomotion/control are usually:

- pelvis/root motion,
- left/right foot contact timing,
- hip/knee/ankle trajectories,
- trunk orientation.

## Important caveat

"SMPL aligns to the robot" does not mean "we recovered the true robot pose".

It means:

- we found a human-shaped latent motion that explains the robot video reasonably well,
- then we project that motion into the robot's joint space.

That is still very useful for bootstrapping, but it should be treated as pseudo labels and filtered before training.

## Linux run checklist

Later on Linux, you will still need:

- Python 3.10
- PyTorch 2.3.0 + CUDA 12.1
- GVHMR requirements
- `inputs/checkpoints/...`
- SMPL and SMPLX body models

Then the first robot attempt should be:

```bash
python tools/demo/demo.py \
  --video /abs/path/video_9.mp4 \
  --video_mask /abs/path/g1_mask.mp4 \
  --output_root outputs/g1_demo \
  -s
```

If the camera is not static:

```bash
python tools/demo/demo.py \
  --video /abs/path/video_9.mp4 \
  --video_mask /abs/path/g1_mask.mp4 \
  --output_root outputs/g1_demo
```

## Expected outcome

The most realistic expectation is:

- the mask helps the tracker stage,
- GVHMR may still produce only a coarse human-like explanation,
- the result is still valuable as a bootstrap signal for retargeting to G1.

That is the path most likely to turn your current videos into something trainable without first building a full robot-specific vision stack.
