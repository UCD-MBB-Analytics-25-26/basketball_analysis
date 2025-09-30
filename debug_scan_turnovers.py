#!/usr/bin/env python3
import os
from utils import read_stub
from ball_aquisition import BallAquisitionDetector
from possession_and_turnover_detector import PossessionAndTurnoverDetector

from configs import STUBS_DEFAULT_PATH

def load_stubs(stub_dir):
    player_tracks = read_stub(True, os.path.join(stub_dir, 'player_track_stubs.pkl'))
    ball_tracks = read_stub(True, os.path.join(stub_dir, 'ball_track_stubs.pkl'))
    player_assignment = read_stub(True, os.path.join(stub_dir, 'player_assignment_stub.pkl'))
    return player_tracks, ball_tracks, player_assignment

if __name__ == '__main__':
    stub_dir = STUBS_DEFAULT_PATH
    player_tracks, ball_tracks, player_assignment = load_stubs(stub_dir)
    ba = BallAquisitionDetector().detect_ball_possession(player_tracks, ball_tracks)
    det = PossessionAndTurnoverDetector()
    possessions, turnovers, stats = det.detect_possessions_and_turnovers(ba, player_assignment, ball_tracks)

    to_frames = {t['frame']: t for t in turnovers}

    def team_of(frame_idx, holder):
        if holder == -1 or frame_idx >= len(player_assignment):
            return -1
        # try exact frame
        t = player_assignment[frame_idx].get(holder, -1)
        if t != -1:
            return t
        # fallback lookback up to 8
        for f in range(max(0, frame_idx-8), frame_idx)[::-1]:
            t = player_assignment[f].get(holder, -1)
            if t != -1:
                return t
        return -1

    events = []
    prev_holder = -1
    prev_team = -1
    for f in range(len(ba)):
        h = ba[f]
        t = team_of(f, h)
        if prev_holder != -1 and h != -1 and h != prev_holder:
            pt = prev_team
            ct = t
            if pt != -1 and ct != -1 and pt != ct:
                events.append((f, prev_holder, pt, h, ct, f in to_frames))
        if h != -1:
            prev_holder = h
            prev_team = t

    print(f"Found {len(events)} cross-team holder changes")
    for (f, ph, pt, ch, ct, has_to) in events[:20]:
        print(f"frame={f} prev_holder={ph}(T{pt}) -> holder={ch}(T{ct}) turnover_logged={has_to}")
    if not events:
        print("No cross-team holder change found in stubs.")
