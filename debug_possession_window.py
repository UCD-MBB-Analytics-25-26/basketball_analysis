#!/usr/bin/env python3
import os
import argparse
from utils import read_stub
from ball_aquisition import BallAquisitionDetector
from team_assigner import TeamAssigner
from possession_and_turnover_detector import PossessionAndTurnoverDetector

from configs import STUBS_DEFAULT_PATH

def load_stubs(stub_dir):
    player_tracks = read_stub(True, os.path.join(stub_dir, 'player_track_stubs.pkl'))
    ball_tracks = read_stub(True, os.path.join(stub_dir, 'ball_track_stubs.pkl'))
    player_assignment = read_stub(True, os.path.join(stub_dir, 'player_assignment_stub.pkl'))
    return player_tracks, ball_tracks, player_assignment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stub_path', default=STUBS_DEFAULT_PATH)
    parser.add_argument('--start_s', type=float, default=1.0)
    parser.add_argument('--end_s', type=float, default=2.0)
    parser.add_argument('--fps', type=float, default=24.0)
    args = parser.parse_args()

    player_tracks, ball_tracks, player_assignment = load_stubs(args.stub_path)

    # Compute ball acquisition from stubs
    ba = BallAquisitionDetector().detect_ball_possession(player_tracks, ball_tracks)

    det = PossessionAndTurnoverDetector()
    possessions, turnovers, stats = det.detect_possessions_and_turnovers(ba, player_assignment, ball_tracks)

    start_f = int(args.start_s * args.fps)
    end_f = int(args.end_s * args.fps)

    print(f"Window frames: {start_f}..{end_f}")

    # Build quick lookup: frame -> turnover
    to_by_frame = {t['frame']: t for t in turnovers}

    for f in range(start_f, min(end_f+1, len(ba))):
        holder = ba[f]
        team = -1
        if holder != -1 and f < len(player_assignment):
            team = player_assignment[f].get(holder, -1)
        to_flag = ' ' if f not in to_by_frame else ' TURNOVER'
        print(f"f={f:04d} holder={holder:3d} team={team}{to_flag}")

    # Also print last possession that ends before or inside window and first one after
    print("\nPossessions touching window:")
    for p in possessions:
        if not (p['end_frame'] < start_f and p['team'] != -1) and not (p['start_frame'] > end_f and p['team'] != -1):
            if p['end_frame'] >= start_f-5 and p['start_frame'] <= end_f+5:
                print(p)

    print("\nTurnovers in/near window:")
    for t in turnovers:
        if start_f-5 <= t['frame'] <= end_f+5:
            print(t)

if __name__ == '__main__':
    main()
