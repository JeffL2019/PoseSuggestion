# Pose Guidance Check

Checks that the sentences from `src/pose_guidance.py` match what real photos show.

```
python evaluation/pose_guidance/check_descriptions.py
```

Needs `data/library/poses.npz`. The photos come from one zip (`instapose_img_247k_part_01`), which
is downloaded once into `data/hf_cache/`.

## Output

The script writes three figures to `results/`:

- `results/descriptions.png`: 12 library photos (6 standing, 6 sitting or low) with their skeletons
  and the description from `describe_pose()`.
- `results/corrections.png`: 4 pairs of photos with the steps from `correct_pose()` to get from the
  first pose to the second.
- `results/states.png`: 5 photos for each body state, to check that each category means what it says.

## How the guidance works

Each pose is read as a set of body states, using thresholds chosen from the spread of all 236,515
library poses. Each state has fixed wording in the `REFERENCE` table, so the same pose always gives
the same sentence, with no AI service needed. Left and right are the person's own left and right.

| Part | States |
|------|--------|
| Body | standing, seated (on a chair, ledge, or step), knees up (sitting or crouching low), legs stretched out |
| Facing | facing the camera, turned about 45 degrees, sideways |
| Legs (standing) | straight, both knees bent, one knee relaxed, one foot up on a step |
| Feet | hip-width, together, wide, crossed at the ankles (standing); legs crossed or not (sitting) |
| Arms | folded across the chest |
| Each hand | by the side, on the hip, at the chest, out to the side, above the head, at the face, in the hair, on the knee, in the lap |
| Head | turned left or right, tilted toward a shoulder |

`describe_pose()` puts these together into a few sentences, for example "Stand with your body turned
about 45 degrees to the side. Shift your weight onto your right leg and relax your left knee. Let both
arms hang naturally by your sides."

`correct_pose()` compares the user's states with the target's and gives up to 3 steps, body first,
then legs, arms, and head. If the two poses are already almost the same it says "You're already there."
After a change like "Sit down." it leaves out steps that go without saying, such as "Straighten both legs."

## What we tried and changed

- A hand counted as "on the hip" by distance alone also caught arms hanging straight down (about three
  quarters of those cases). It now also needs a bent elbow, and only applies when standing.
- Folded arms and hands on hips were often confused with hands resting on the lap when sitting, so
  both are now only checked when standing.
- We tried a separate kneeling state and a chin up/down state. In `states.png` most of the photos
  in those rows were wrong, so we dropped them.
- A head tilt needed a larger ear height difference before it matched the photos.

## Known limitations

- Photos are 2D, so left and right overlap when someone is side-on. Feet, folded arms, and head
  direction are only described when the person faces the camera.
- When the legs are cut off by the photo frame, MediaPipe guesses the knees, so standing or sitting
  can be wrong.
- "Sit or crouch down low" also covers kneeling, which looks the same from the front.
- Standing with one foot propped up high can read as sitting, since one knee is at hip height either way.
