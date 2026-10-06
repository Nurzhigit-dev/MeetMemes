"""Decides which triggers (gestures, two-hand shapes, expressions) are on right now."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .face import FaceState, face_geometry, hand_at_mouth, person_distance
from .gestures import Hand, classify_pair

REACH = 5.0  # how far from you (in face widths, see person_distance) your hands can be and still count


@dataclass
class Triggers:
    names: set[str] = field(default_factory=set)
    anchors: dict[str, Hand] = field(default_factory=dict)  # what to place a meme next to (has .box)
    hands: list[Hand] = field(default_factory=list)          # the hands that were listened to


def your_hands(hands: list[Hand], face: FaceState | None, aspect: float) -> list[Hand]:
    """Only the hands of the person we're following: nearer to them than to anyone else (measured
    in each face's own width, so someone further back isn't at a disadvantage), and within arm's
    reach. Without a face to go by, every hand counts."""
    if face is None:
        return list(hands)
    me = face_geometry(face.points, aspect)
    others = [face_geometry(p, aspect) for p in face.others]
    kept = []
    for hand in hands:
        x, y = hand.points[[0, 5, 9, 13, 17]].mean(axis=0) * (aspect, 1.0)  # palm centre
        mine = float(person_distance(x, y, *me))
        if mine <= REACH and all(float(person_distance(x, y, *o)) > mine for o in others):
            kept.append(hand)
    return kept


def in_front_of_chest(hand: Hand, face: FaceState, aspect: float) -> bool:
    """Is the hand below your mouth and roughly in front of you (not far off to the side)?"""
    pts = face.points * (aspect, 1.0)
    width = float(np.linalg.norm(pts[454] - pts[234]))              # cheek to cheek
    palm = hand.points[[0, 5, 9, 13, 17]].mean(axis=0) * (aspect, 1.0)
    centre_x = (pts[234][0] + pts[454][0]) / 2
    return palm[1] > pts[14][1] and abs(palm[0] - centre_x) < 2.0 * width


def find_triggers(hands: list[Hand], face_now: FaceState | None, face_recent: FaceState | None,
                  aspect: float, focus: bool = True) -> Triggers:
    """Combine what the hand and face trackers see.

    With `focus`, only the followed person's hands count (see your_hands). Two-hand shapes and a
    finger at the mouth "use up" the hands involved, so a praying pair of hands doesn't also fire
    open_palm.
    """
    if focus:
        hands = your_hands(hands, face_recent, aspect)
    out = Triggers(hands=list(hands))
    used: set[int] = set()

    pair = classify_pair(hands, aspect)
    if pair:
        out.names.add(pair)
        out.anchors[pair] = Hand(pair, None, np.concatenate([h.points for h in hands]))
        used.update((0, 1))

    for i, hand in enumerate(hands):
        if i in used:
            continue
        if face_recent is not None and hand_at_mouth(hand, face_recent, aspect):
            out.names.add("thinking")
            out.anchors.setdefault("thinking", hand)
        elif (hand.gesture == "pointing_at_me" and face_recent is not None
              and not in_front_of_chest(hand, face_recent, aspect)):
            continue  # pointing back over a shoulder or at something behind you, not at yourself
        elif hand.gesture:
            out.names.add(hand.gesture)
            out.anchors.setdefault(hand.gesture, hand)

    if face_now is not None:
        for name in face_now.names:
            out.names.add(name)
            out.anchors[name] = Hand(name, None, face_now.points)
    return out
