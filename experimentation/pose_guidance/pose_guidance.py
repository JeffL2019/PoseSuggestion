"""
Pose guidance: turns a 44-number pose into text instructions.

describe_pose(): describes a pose (no one in the photo yet)
correct_pose(): steps from the user's pose to a target pose (someone in the photo)

Pose -> body states (thresholds below) -> words (REFERENCE table).
Left/right = the person's own left/right.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from pose_extraction import NAMES

COL = {name: i for i, name in enumerate(NAMES)}

# Thresholds (from the spread of all 236,515 library poses)
# Units: torso lengths, y down from the hips (shoulders = -1, nose ~ -1.36)
STANDING_KNEE_DROP = 0.65   # standing: knee height
SEATED_ANKLE_DROP = 0.7     # seated: ankle height
LEGS_OUT_KNEE = 140         # legs out: min knee angle (degrees)
LEGS_OUT_ANKLE_DROP = 0.6   # legs out: max ankle height
FACING_CAMERA = 0.5         # facing: min shoulder width
SIDE_ON = 0.2               # sideways: max shoulder width
STRAIGHT_KNEE = 150         # straight knee: min angle (degrees)
LIFTED_KNEE = 120           # lifted leg: max knee angle (degrees)
LIFTED_FOOT = 0.15          # lifted leg: min ankle height difference
FEET_WIDE = 1.6             # wide stance: ankle gap in hip widths
FEET_TOGETHER = 0.5         # feet together: ankle gap in hip widths
FEET_CROSSED = 0.05         # crossed ankles: min swap distance
LEGS_CROSSED_KNEES = 0.2    # crossed legs: max knee gap
HAND_NEAR_FACE = 0.5        # hand at face: wrist to nose distance
HAND_IN_HAIR = 0.15         # hand in hair: wrist above the nose by this
HAND_OVERHEAD = -1.45       # hand overhead: wrist height
FOLDED_ARMS = 0.45          # folded arms: wrist to opposite elbow distance
FOLDED_HEIGHT = (-0.95, -0.35)  # folded arms: wrist height range
HAND_ON_HIP = 0.3           # hand on hip: wrist to hip distance
HIP_ELBOW = 140             # hand on hip: max elbow angle (degrees), rules out hanging arms
HAND_ON_KNEE = 0.3          # hand on knee: wrist to knee distance
HAND_OUT = 0.5              # arm out: wrist past the shoulder
HAND_RAISED = -0.8          # hand at chest: wrist height
HEAD_TURN = 0.35            # head turn: nose offset in ear widths
HEAD_TILT = 0.5             # head tilt: ear height difference in ear widths
ALREADY_THERE = 0.1         # same pose: mean joint distance (random pair ~0.56, nearest match ~0.15)
ALREADY_THERE_MESSAGE = "You're already there."

# Reference library: words for each body state
# describe = pose from scratch, instruct = what to change
# {side} = left/right, {other} = opposite side, "" = nothing to say
REFERENCE = {
    "body": {
        "standing": {"describe": "Stand", "instruct": "Stand up."},
        "seated": {"describe": "Sit on a chair, ledge, or step with your feet on the ground,",
                   "instruct": "Sit down on a chair, ledge, or step with your feet on the ground."},
        "knees_up": {"describe": "Sit or crouch down low with your knees bent up toward you,",
                     "instruct": "Sit or crouch down low with your knees bent up toward you."},
        "legs_out": {"describe": "Sit on the ground with your legs stretched out in front of you,",
                     "instruct": "Sit on the ground and stretch your legs out in front of you."},
    },
    "facing": {
        "facing": {"describe": "facing the camera.", "instruct": "Turn to face the camera."},
        "angled": {"describe": "with your body turned about 45 degrees to the side.",
                   "instruct": "Turn your body about 45 degrees to the side."},
        "side": {"describe": "turned sideways to the camera.", "instruct": "Turn sideways to the camera."},
    },
    "legs": {
        "straight": {"describe": "", "instruct": "Straighten both legs."},
        "both_bent": {"describe": "Bend both knees slightly.", "instruct": "Bend both knees slightly."},
        "relaxed": {"describe": "Shift your weight onto your {other} leg and relax your {side} knee.",
                    "instruct": "Shift your weight onto your {other} leg and relax your {side} knee."},
        "lifted": {"describe": "Bend your {side} knee and rest that foot on a step or ledge.",
                   "instruct": "Bend your {side} knee and rest that foot on a step or ledge."},
    },
    "feet": {
        "apart": {"describe": "", "instruct": "Stand with your feet about hip-width apart."},
        "together": {"describe": "Keep your feet together.", "instruct": "Bring your feet together."},
        "wide": {"describe": "Keep your feet wider than your shoulders.",
                 "instruct": "Step your feet out wider than your shoulders."},
        "crossed": {"describe": "Cross one foot over the other at the ankles.",
                    "instruct": "Cross one foot over the other at the ankles."},
        "legs_crossed": {"describe": "Cross your legs.", "instruct": "Cross your legs."},
        "legs_uncrossed": {"describe": "", "instruct": "Uncross your legs."},
    },
    "arms": {
        "folded": {"describe": "Fold your arms across your chest.", "instruct": "Fold your arms across your chest."},
    },
    "hand": {
        "side": {"describe": "let your {side} arm hang naturally by your side",
                 "both": "let both arms hang naturally by your sides"},
        "hip": {"describe": "put your {side} hand on your hip with your elbow pointing out",
                "both": "put both hands on your hips with your elbows pointing out"},
        "chest": {"describe": "bend your {side} elbow and hold that hand in front of your chest",
                  "both": "bend both elbows and hold your hands in front of your chest"},
        "out": {"describe": "stretch your {side} arm out to the side",
                "both": "stretch both arms out to the sides"},
        "overhead": {"describe": "raise your {side} hand above your head",
                     "both": "raise both hands above your head"},
        "face": {"describe": "bring your {side} hand up to your chin or cheek",
                 "both": "bring both hands up to your face"},
        "hair": {"describe": "rest your {side} hand on your head or in your hair",
                 "both": "rest both hands on your head or in your hair"},
        "knee": {"describe": "rest your {side} hand on your knee", "both": "rest both hands on your knees"},
        "lap": {"describe": "rest your {side} hand in your lap", "both": "rest both hands in your lap"},
    },
    "head_turn": {
        "forward": {"describe": "", "instruct": "Look straight at the camera."},
        "left": {"describe": "turn your head to your left", "instruct": "Turn your head to your left."},
        "right": {"describe": "turn your head to your right", "instruct": "Turn your head to your right."},
    },
    "head_tilt": {
        "level": {"describe": "", "instruct": "Keep your head level."},
        "left": {"describe": "tilt your head toward your left shoulder",
                 "instruct": "Tilt your head toward your left shoulder."},
        "right": {"describe": "tilt your head toward your right shoulder",
                  "instruct": "Tilt your head toward your right shoulder."},
    },
}


def _point(pose, name):
    """x, y of one landmark."""
    i = COL[name] * 2
    return np.array([pose[i], pose[i + 1]])


def _angle(pose, a, b, c):
    """Angle at landmark b between a and c (degrees)."""
    u = _point(pose, a) - _point(pose, b)
    v = _point(pose, c) - _point(pose, b)
    cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def _body(pose):
    """Body position: standing, seated, knees_up, or legs_out."""
    knee_drop = (_point(pose, "L_knee")[1] + _point(pose, "R_knee")[1]) / 2
    ankle_drop = (_point(pose, "L_ank")[1] + _point(pose, "R_ank")[1]) / 2
    knee_angle = (_angle(pose, "L_hip", "L_knee", "L_ank") + _angle(pose, "R_hip", "R_knee", "R_ank")) / 2
    if knee_drop > STANDING_KNEE_DROP:
        return "standing"
    if knee_angle > LEGS_OUT_KNEE and ankle_drop < LEGS_OUT_ANKLE_DROP:
        return "legs_out"
    if ankle_drop > SEATED_ANKLE_DROP:
        return "seated"
    return "knees_up"   # also covers kneeling (looks the same from the front)


def _hand(pose, side, body):
    """Where one hand is (see REFERENCE["hand"])."""
    s = side[0].upper()
    wrist = _point(pose, f"{s}_wri")
    nose = _point(pose, "nose")
    # Face, hair, overhead
    if np.linalg.norm(wrist - nose) < HAND_NEAR_FACE:
        return "hair" if wrist[1] < nose[1] - HAND_IN_HAIR else "face"
    if wrist[1] < HAND_OVERHEAD:
        return "overhead"
    # Hip: standing only (seated, it's usually on the thigh)
    near_hip = np.linalg.norm(wrist - _point(pose, f"{s}_hip")) < HAND_ON_HIP
    if body == "standing" and near_hip and _angle(pose, f"{s}_sho", f"{s}_elb", f"{s}_wri") < HIP_ELBOW:
        return "hip"
    # Knee, lap: seated only
    if body != "standing":
        knee = min(np.linalg.norm(wrist - _point(pose, "L_knee")), np.linalg.norm(wrist - _point(pose, "R_knee")))
        if knee < HAND_ON_KNEE:
            return "knee"
        if wrist[1] > -0.2 and abs(wrist[0]) < 0.5:
            return "lap"
    # Out, chest, side (left side = larger x)
    outward = (wrist[0] - _point(pose, f"{s}_sho")[0]) * (1 if s == "L" else -1)
    if outward > HAND_OUT:
        return "out"
    if wrist[1] < HAND_RAISED:
        return "chest"
    return "side"


def pose_states(pose):
    """
    Read the body states of one pose.

    Args:
        pose (np.ndarray): Normalized 44-number pose.

    Returns:
        dict: One value per REFERENCE key, plus left_hand and right_hand.
            None when it can't be judged (e.g. feet when sideways).
    """
    # Body, facing
    body = _body(pose)
    shoulder_width = _point(pose, "L_sho")[0] - _point(pose, "R_sho")[0]
    facing = ("facing" if shoulder_width >= FACING_CAMERA
              else "angled" if shoulder_width >= SIDE_ON else "side")
    states = {"body": body, "facing": facing, "legs": None, "legs_side": None, "feet": None,
              "arms": None, "head_turn": None, "head_tilt": None}

    # Legs: standing only
    if body == "standing":
        bent = {side: _angle(pose, f"{side[0].upper()}_hip", f"{side[0].upper()}_knee",
                             f"{side[0].upper()}_ank") for side in ("left", "right")}
        ankle_gap = _point(pose, "L_ank")[1] - _point(pose, "R_ank")[1]
        if min(bent.values()) >= STRAIGHT_KNEE:
            states["legs"] = "straight"
        elif max(bent.values()) < STRAIGHT_KNEE:
            states["legs"] = "both_bent"
        else:
            side = min(bent, key=bent.get)
            # Raised foot = smaller y
            raised = ankle_gap < -LIFTED_FOOT if side == "left" else ankle_gap > LIFTED_FOOT
            states["legs"] = "lifted" if bent[side] < LIFTED_KNEE and raised else "relaxed"
            states["legs_side"] = side

    # Feet, folded arms, head: facing only (left and right overlap when sideways)
    if facing == "facing":
        hip_width = abs(_point(pose, "L_hip")[0] - _point(pose, "R_hip")[0]) + 1e-6
        gap = _point(pose, "L_ank")[0] - _point(pose, "R_ank")[0]
        if body == "standing":
            if gap < -FEET_CROSSED:
                states["feet"] = "crossed"
            elif abs(gap) / hip_width >= FEET_WIDE:
                states["feet"] = "wide"
            elif abs(gap) / hip_width <= FEET_TOGETHER:
                states["feet"] = "together"
            else:
                states["feet"] = "apart"
        elif body in ("seated", "knees_up"):
            knee_gap = _point(pose, "L_knee")[0] - _point(pose, "R_knee")[0]
            crossed = abs(knee_gap) < LEGS_CROSSED_KNEES and (gap < -FEET_CROSSED or knee_gap < 0)
            states["feet"] = "legs_crossed" if crossed else "legs_uncrossed"

        # Folded arms: standing only
        folded = max(np.linalg.norm(_point(pose, "L_wri") - _point(pose, "R_elb")),
                     np.linalg.norm(_point(pose, "R_wri") - _point(pose, "L_elb")))
        heights = [_point(pose, f"{s}_wri")[1] for s in "LR"]
        level = all(FOLDED_HEIGHT[0] < h < FOLDED_HEIGHT[1] for h in heights)
        if body == "standing" and folded < FOLDED_ARMS and level:
            states["arms"] = "folded"

        # Head turn, tilt
        left_ear, right_ear = _point(pose, "L_ear"), _point(pose, "R_ear")
        ear_width = abs(left_ear[0] - right_ear[0]) + 1e-6
        nose = _point(pose, "nose")
        turn = (nose[0] - (left_ear[0] + right_ear[0]) / 2) / ear_width
        states["head_turn"] = "left" if turn > HEAD_TURN else "right" if turn < -HEAD_TURN else "forward"
        # Left ear higher = tilt toward the right shoulder
        tilt = (left_ear[1] - right_ear[1]) / ear_width
        states["head_tilt"] = "right" if tilt < -HEAD_TILT else "left" if tilt > HEAD_TILT else "level"

    # Hands
    for side in ("left", "right"):
        states[f"{side}_hand"] = _hand(pose, side, body)
    return states


def _say(key, value, side=None, style="describe"):
    """Words for one state from REFERENCE."""
    other = {"left": "right", "right": "left"}.get(side)
    return REFERENCE[key][value][style].format(side=side, other=other)


def _sentence(text):
    """Capitalize and end with a period."""
    text = text.strip()
    return text[0].upper() + text[1:] + ("" if text.endswith(".") else ".")


def _hands_phrase(states):
    """Both hands as one or two sentences."""
    if states["arms"] == "folded":
        return REFERENCE["arms"]["folded"]["describe"]
    left, right = states["left_hand"], states["right_hand"]
    if left == right:
        return _sentence(REFERENCE["hand"][left]["both"])
    return _sentence(_say("hand", left, "left")) + " " + _sentence(_say("hand", right, "right"))


def describe_pose(pose):
    """
    Describe a pose for a user who isn't in the photo yet.

    Args:
        pose (np.ndarray): Normalized 44-number pose.

    Returns:
        str: e.g. "Sit on a chair, ledge, or step with your feet on the ground, facing the
            camera. Cross your legs. Rest both hands in your lap."
    """
    states = pose_states(pose)
    # Body, legs, feet, hands
    sentences = [_say("body", states["body"]) + " " + _say("facing", states["facing"])]
    if states["legs"]:
        sentences.append(_say("legs", states["legs"], states["legs_side"]))
    if states["feet"]:
        sentences.append(_say("feet", states["feet"]))
    sentences.append(_hands_phrase(states))
    # Head
    turn, tilt = (_say(key, states[key]) if states[key] else "" for key in ("head_turn", "head_tilt"))
    if turn and tilt:
        tilt = tilt.replace("tilt your head", "tilt it")   # avoid repeating "your head"
    head = " and ".join(h for h in (turn, tilt) if h)
    if head:
        sentences.append(_sentence(head))
    return " ".join(s for s in sentences if s)


def correct_pose(user_pose, target_pose, max_steps=3):
    """
    Steps from the user's pose to the target pose, most important first.
    Order: body, legs, arms, head (same as the InstaPose paper).

    Args:
        user_pose (np.ndarray): User's current normalized 44-number pose.
        target_pose (np.ndarray): Suggested pose.
        max_steps (int): Max number of steps. Default 3.

    Returns:
        list[str]: e.g. ["Bend both knees slightly."], or ["You're already there."]
    """
    # Already there: mean joint distance (torso lengths)
    gap = np.linalg.norm(np.reshape(user_pose, (-1, 2)) - np.reshape(target_pose, (-1, 2)), axis=1).mean()
    if gap < ALREADY_THERE:
        return [ALREADY_THERE_MESSAGE]

    now, goal = pose_states(user_pose), pose_states(target_pose)
    # Body changed: describe wording for legs/feet (skips defaults like "Straighten both legs.")
    moved = now["body"] != goal["body"]
    legs_style = "describe" if moved else "instruct"
    # Body, facing
    steps = []
    for key in ("body", "facing"):
        if now[key] != goal[key]:
            steps.append(_say(key, goal[key], style="instruct"))
    # Legs, feet
    if goal["legs"] and (now["legs"], now["legs_side"]) != (goal["legs"], goal["legs_side"]):
        steps.append(_say("legs", goal["legs"], goal["legs_side"], style=legs_style))
    if goal["feet"] and (now["feet"] or moved) and now["feet"] != goal["feet"]:
        steps.append(_say("feet", goal["feet"], style=legs_style))
    # Arms, hands
    if goal["arms"] == "folded" and now["arms"] != "folded":
        steps.append(_say("arms", "folded", style="instruct"))
    elif goal["arms"] != "folded":
        changed = [side for side in ("left", "right")
                   if now[f"{side}_hand"] != goal[f"{side}_hand"] or now["arms"] == "folded"]
        # Same goal for both hands: one step
        if len(changed) == 2 and goal["left_hand"] == goal["right_hand"]:
            steps.append(_sentence(REFERENCE["hand"][goal["left_hand"]]["both"]))
        else:
            steps += [_sentence(_say("hand", goal[f"{side}_hand"], side)) for side in changed]
    # Head
    for key in ("head_turn", "head_tilt"):
        if goal[key] and now[key] and now[key] != goal[key]:
            steps.append(_say(key, goal[key], style="instruct"))
    steps = [s for s in steps if s]
    return steps[:max_steps] or [ALREADY_THERE_MESSAGE]
