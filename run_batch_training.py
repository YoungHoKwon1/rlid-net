#!/usr/bin/env python3
"""
RLID-NET Batch Training Script
여러 설정으로 연속 학습을 실행하는 스크립트
"""

import subprocess
import sys
import re
import time
import os
import argparse
from datetime import datetime

from src.utils.config import DEFAULT_INP_FILE

def run_training(episodes, steps, runoff_weight=0.7, cost_weight=0.3, output_suffix="", inp_file=DEFAULT_INP_FILE, seed=None, scenario="testbed"):
    """단일 학습 실행"""
    print(f"\n{'='*60}")
    print(f"학습 시작: {episodes} episodes, {steps} steps")
    print(f"가중치: runoff_weight={runoff_weight}, cost_weight={cost_weight}")
    print(f"입력 파일: {inp_file}")
    print(f"{'='*60}")
    
    # 출력 디렉토리 설정
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"./results/batch_{episodes}_{steps}_{timestamp}{output_suffix}"
    
    # 명령어 구성
    cmd = [
        sys.executable, 'main.py',
        '--episodes', str(episodes),
        '--output-dir', output_dir,
        '--inp-file', inp_file,
        '--scenario', scenario
    ]
    
    # 환경변수로 설정 값들 전달
    env = os.environ.copy()
    env['RLID_MAX_STEPS'] = str(steps)
    env['RLID_RUNOFF_WEIGHT'] = str(runoff_weight)
    env['RLID_COST_WEIGHT'] = str(cost_weight)
    
    print(f"실행 명령어: {' '.join(cmd)}")
    print(f"출력 디렉토리: {output_dir}")
    print(f"Step 수: {steps}")
    print(f"Runoff 가중치: {runoff_weight}")
    print(f"Cost 가중치: {cost_weight}")
    
    if seed is None:
        match = re.search(r'_seed(\d+)(?:_|$)', output_suffix)
        seed = int(match[1]) if match else 0
    cmd.extend(['--seed', str(seed)])
    start_time = time.time()
    
    try:
        # 실시간 출력으로 실행
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env
        )
        
        # 실시간 출력
        for line in process.stdout:
            print(line, end='')
        
        process.wait()
        end_time = time.time()
        
        if process.returncode == 0:
            print(f"\n학습 완료! (소요시간: {end_time-start_time:.1f}초)")
            return True
        else:
            print(f"\n학습 실패 (종료 코드: {process.returncode})")
            return False
            
    except Exception as e:
        print(f"실행 중 오류 발생: {e}")
        return False

def main():
    """메인 실행 함수"""
    parser = argparse.ArgumentParser(description='RLID-NET Batch Training Script')
    parser.add_argument('--inp-file', type=str,
                       help='Input SWMM INP file for the batch runs')
    parser.add_argument('--scenario', choices=['testbed', 'seocho'], default='testbed')
    parser.add_argument('--all-weights', action='store_true',
                       help='Run all eleven Table S11 weight combinations')
    parser.add_argument('--seed', type=int, action='append', help='Repeat to use multiple distinct seeds')
    args = parser.parse_args()
    if args.scenario == 'seocho' and args.all_weights:
        parser.error('The manuscript Seocho case uses equal weights')
    if args.scenario == 'seocho' and args.inp_file is None:
        parser.error('--scenario seocho requires an explicit Seocho input file')
    if args.seed and any(not 0 <= seed < 2**32 for seed in args.seed):
        parser.error('--seed must be between 0 and 4294967295')

    if args.inp_file is None:
        args.inp_file = DEFAULT_INP_FILE

    print("RLID-NET Batch Training 시작")
    print(f"입력 파일: {args.inp_file}")
    print(f"시작 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 실행할 설정들
    configurations = [(800, 50, 0.5, 0.5, "_w5050")]

    results = []

    if args.all_weights:
        configurations = [
            (800, 50, tenth / 10, (10 - tenth) / 10, f"_w{10*tenth:02d}{100-10*tenth:02d}")
            for tenth in range(11)
        ]
    elif args.scenario == "seocho":
        configurations = [(800, 50, 0.5, 0.5, "_seocho_w5050")]

    seeded_configs = [
        (episodes, steps, wf, wc, f"{suffix}_seed{seed}" if seed is not None else suffix, seed)
        for episodes, steps, wf, wc, suffix in configurations
        for seed in dict.fromkeys(args.seed or [None])
    ]

    for i, (episodes, steps, runoff_weight, cost_weight, suffix, seed) in enumerate(seeded_configs, 1):
        print(f"\n[{i}/{len(seeded_configs)}] 설정 실행 중...")
        
        success = run_training(episodes, steps, runoff_weight, cost_weight, suffix,
                               args.inp_file, seed=seed, scenario=args.scenario)
        results.append({
            'episodes': episodes,
            'steps': steps,
            'runoff_weight': runoff_weight,
            'cost_weight': cost_weight,
            'suffix': suffix,
            'success': success,
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        })
        
        # 다음 실행 전 잠시 대기
        if i < len(seeded_configs):
            print(f"\n10초 후 다음 설정 실행...")
            time.sleep(10)
    
    # 결과 요약
    print(f"\n{'='*60}")
    print("배치 학습 결과 요약")
    print(f"{'='*60}")
    
    successful = 0
    for result in results:
        status = "성공" if result['success'] else "실패"
        print(f"Episodes: {result['episodes']:3d}, Steps: {result['steps']:3d}, "
              f"W: {result['runoff_weight']:.1f}/{result['cost_weight']:.1f} "
              f"({result['suffix']}) - {status}")
        if result['success']:
            successful += 1
    
    print(f"\n총 {len(results)}개 설정 중 {successful}개 성공")
    print(f"완료 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main() 