# Order-Preserving Patch Embedding for PatchTST in System-Call HIDS (LID-DS 2021)

2026년 2학기 기말고사 실험 논문 「시스템 콜 기반 호스트 침입 탐지를 위한 PatchTST의 순서 보존 패치 임베딩: LID-DS 2021 사전 고정 실험과 Ablation 분석」의 코드와 결과입니다.

## 요약
- 기존 PatchTST(시스템 콜 토큰용)는 patch 안 이벤트 임베딩을 **평균**하고 출력을 **복제**하므로 patch 안 순서를 보지 못합니다.
- 제안 OP-Patch: 펼친 patch → Linear 입력, Linear flatten head로 이벤트별 출력 (P=8, P=4, P=8/S=4 겹침).
- 사전 고정 판정(2026-11-23): top-3 집계, seed 3개 평균, AUROC +0.01 이상이고 macro-F1 하락 없음 → 채택.
- 결과: AUROC −0.036, macro-F1 −0.035 → **기각**. 자세한 표는 `SUMMARY.md`.

## 구성
```
code/src/ppe/encoders.py   # PT-Mean(기준) / OP-Patch 인코더 (LinPatchEncoder)
code/src/ppe/__main__.py   # LOSO fold 학습 실행기 (train-one / train / report)
code/src/ppe/report.py     # 지표 계산 → report/*.csv, SUMMARY.md
code/config/base.yaml      # 하이퍼파라미터 (round4 / loso_unseen_attack와 동일)
code/scripts/run_all.sh    # 전체 grid 실행 (seed 42: 5개 소스, seed 43·44: 3개 소스)
results/report/            # rows.csv(실행별 지표), per_scenario.csv, verdict.json
results/runs/<source>/<fold>/seed_<n>/  # config, history, results JSON
results/logs/              # 실행 로그
SUMMARY.md                 # 자동 생성 결과 요약
docs/EXPERIMENT_NOTES.md   # 실험 설계와 사전 고정 내용 (원 README)
```

## 실행
```bash
nohup setsid ./code/scripts/run_all.sh > run_all.log 2>&1 &
./code/scripts/ppe.sh report
```
주의: 이 저장소는 실험 P2(인코더 교체)만 담고 있습니다. 데이터 준비·SSL·fine-tune·MIL 파이프라인은 상위 실험 폴더의
`loso_unseen_attack`, `round4`, `src(hids)` 모듈을 import하며(`code/scripts/ppe.sh`의 PYTHONPATH 참조), LID-DS 2021 원본 데이터는 포함하지 않습니다.

## 데이터
LID-DS 2021 (Grimmer et al., CRITIS 2022): https://github.com/LID-DS/LID-DS
