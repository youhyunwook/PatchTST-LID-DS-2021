# P2: PatchTST의 patch 임베딩이 patch 안 순서를 버리는 문제 수정

결과는 [SUMMARY.md](SUMMARY.md)(자동 생성)와 이 파일 끝의 "결과" 절에 있습니다.

## 왜 이 실험인가

recording_level과 round4의 PatchTST([src/hids/models.py](../src/hids/models.py) `PatchTSTEncoder`)는

- 입력: patch 안 이벤트 8개의 임베딩을 **평균**해 patch 벡터 하나로 만들고,
- 출력: patch 출력을 이벤트 8개에 **그대로 복사**합니다.

그래서 patch 안 syscall 순서를 전혀 보지 못합니다(patch = syscall 가방). 이벤트 두 개를 바꿔도 출력이 같다는 것을 확인했습니다([src/ppe/encoders.py](src/ppe/encoders.py) 단위 확인).
원래 PatchTST는 patch를 펼쳐(flatten) 선형 투영합니다. 지금까지 LID-DS의 공격 신호는 "같은 스레드 안의 정확한 syscall 순서"였으므로(새 3-gram), 이전의 모든 PatchTST 결과가 이 구현에 묶여 있었습니다.

## 설계

loso_unseen_attack의 fold 실행 코드(`loso.train.run_one`, round4 하이퍼파라미터, SSL → 창 라벨 fine-tune → 모든 창 점수 → `top3` / `mil_valcv_nolen`)를 그대로 쓰고 인코더만 바꿉니다.
입력은 syscall만입니다(순서 효과만 보기 위해). 다른 실험 폴더는 읽기만 합니다.

| 소스 | 인코더 | 매개변수 |
|---|---|---|
| `pt_mean` | 대조군: 기존 PatchTST (patch 평균 입력, 복사 출력), patch 8 | 약 37만 |
| `pt_lin` | 순서 보존: 펼친 patch → Linear 입력, Linear "flatten head"로 이벤트 출력, patch 8 | 약 52만 |
| `pt_lin_p4` | 같음, patch 4 | 약 45만 |
| `pt_lin_ov` | 같음, patch 8 / stride 4 (겹침, 이벤트 출력 = 덮는 patch 출력의 평균) | 약 52만 |
| `mamba` | Mamba2 (참고, 같은 파이프라인) | |

- PatchTST 계열은 양방향이라 SSL은 masked 예측만 씁니다(next-event는 미래가 새므로 끔). Mamba는 원래대로 masked + next.
- fold: `ALL_SEEN`(본 공격) + G2 4개(CVE-2014-0160, CVE-2017-7529, CVE-2019-5418, ZipSlip; thread_normalref_encoder 1단계와 같음).
- seed: 42는 5개 소스 모두, 43 / 44는 `pt_mean`, `pt_lin`, `mamba`만.

## 지표 ([src/ppe/report.py](src/ppe/report.py))

- 본 공격(ALL_SEEN): test 녹화 AUROC, macro-F1(val threshold, FPR ≤ 8%), TPR@1%FPR, G2 시나리오별 TPR.
- 처음 보는 공격(fold S): S 공격의 재현율(fold threshold), TPR@1%FPR(test 정상 전체), AUROC(시나리오 안 / 전체 정상 대비).
- 집계 `top3`와 `mil_valcv_nolen` 둘 다.

## 실행 전에 고정한 것 (2026-11-23)

- **주 비교:** `pt_lin` vs `pt_mean`, seed 3개 평균, 집계 `top3`(인코더 차이가 가장 직접 드러나는 집계).
- **판정:** 본 공격 AUROC가 +0.01 이상 오르고 macro-F1이 내려가지 않으면 "순서 보존 patch 임베딩이 도움이 된다"로 채택합니다.
  처음 보는 공격(G2 4개 fold 재현율 평균)은 함께 보고하고, ±0.05 이상 차이만 해석합니다(fold 4개, 시나리오당 공격 24개).
- `pt_lin_p4`, `pt_lin_ov`는 seed 1개 탐색입니다.
- **사전 예상:** 본 공격 AUROC는 오를 가능성이 있음(patch 평균 PatchTST는 CVE-2014-0160 0.29, ZipSlip 0.22로 특히 약했음). 처음 보는 공격은 지도학습 목표가 그대로라 거의 0 근처일 것.

## 실행

```bash
nohup setsid ./scripts/run_all.sh > run_all.log 2>&1 &    # 학습 (재실행하면 끝난 run은 건너뜀)
./scripts/ppe.sh report
```
