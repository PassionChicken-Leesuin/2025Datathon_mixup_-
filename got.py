import os
import argparse
import traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from openai import OpenAI

from got_prompts import got_prompt


# =========================
# .env 로드
# =========================
env_path = Path(__file__).with_name(".env")
load_dotenv(dotenv_path=env_path)

print("[DEBUG] .env path:", env_path)
print("[DEBUG] KEY1:", os.getenv("UPSTAGE_API_KEY_1"))
print("[DEBUG] KEY2:", os.getenv("UPSTAGE_API_KEY_2"))


# =========================
# Upstage 클라이언트 생성
# =========================
def build_clients():
    """
    UPSTAGE_API_KEY_1 ~ UPSTAGE_API_KEY_3 을 읽어서
    존재하는 키들만으로 OpenAI 클라이언트 리스트를 만든다.
    아무 것도 없으면 UPSTAGE_API_KEY 단일 키 사용.
    """
    api_keys = []
    for i in range(1, 4):
        key = os.getenv(f"UPSTAGE_API_KEY_{i}")
        if key:
            api_keys.append(key)

    if not api_keys:
        single_key = os.getenv("UPSTAGE_API_KEY")
        if not single_key:
            raise ValueError(
                "환경변수에 UPSTAGE_API_KEY_1~4 또는 UPSTAGE_API_KEY 중 하나도 없습니다."
            )
        api_keys.append(single_key)

    clients = [
        OpenAI(api_key=key, base_url="https://api.upstage.ai/v1")
        for key in api_keys
    ]
    print(f"✅ 사용할 API 키 개수: {len(clients)}개")
    return clients


# =========================
# 한 행에 대해 API 한 번 호출
# =========================
def call_model(idx, row, client, client_idx, model_name):
    """
    한 행에 대해 API 한 번 호출하는 함수.
    - idx: 행 인덱스
    - row: 해당 행 (Series)
    - client: 사용할 OpenAI 클라이언트
    - client_idx: 사용 중인 클라이언트 인덱스(키 번호 체크용)
    - model_name: 모델 이름 (예: 'solar-pro2')
    """
    text = str(row["original_sentence"])

    print(f"[START] idx={idx}, client_idx={client_idx}, id={row['id']}")
    print(f"[START] idx={idx} text preview: {text[:60]}...")

    try:
        prompt = got_prompt.format(text=text)

        print(f"[CALL] idx={idx}, client_idx={client_idx}, model={model_name}")
        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "당신은 한자, 고어, 한문, 영어 혼용문을 '현대' 한국어 문장으로 변환하는 전문가입니다. "
                        "원문에 등장하는 모든 정보(인물, 기관, 사건, 장소, 시점, 수량, 괄호 안 용어 등)를 가능한 한 누락 없이 보존해야 하지만, 최종 출력문에는 '한문','한자'가 포함하지 마십시오. "
                        "원문에 없는 새로운 사실이나 해석을 창작하지 말고, 의미를 왜곡하지 않은 선에서만 표현을 현대적으로 바꾸십시오. "
                        "출력은 항상 완성된 현대 한국어 문장 1개만 포함해야 하며, 추가 설명이나 해설, 메타 코멘트는 절대 출력하지 마십시오."
                        "최종 출력문에는 '한문','한자'를 절대 포함하지 마십시오."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            temperature=0.0,
        )

        corrected = resp.choices[0].message.content.strip()
        print(f"[DONE] idx={idx}, client_idx={client_idx}, len={len(corrected)}")
        print(f"[DONE] idx={idx} answer preview: {corrected[:60]}...")

        return idx, row["id"], text, corrected

    except Exception as e:
        # 개별 태스크 안에서도 한 번 로그 찍고, main 쪽에서 다시 잡을 수 있게 예외 재던짐
        print(f"❌ [ERROR in call_model] idx={idx}, client_idx={client_idx}, id={row['id']}: {e}")
        traceback.print_exc()
        # idx 정보를 포함해서 다시 raise (main에서 알 수 있게)
        raise RuntimeError(f"idx={idx}, client_idx={client_idx}, id={row['id']}, error={e}") from e


# =========================
# main
# =========================
def main():
    parser = argparse.ArgumentParser(
        description="Generate modified sentences using Upstage API (multi-key parallel)"
    )
    parser.add_argument("--input", default="data/train_dataset.csv")
    parser.add_argument("--output", default="submission_got_parallel2(train).csv")
    parser.add_argument("--model", default="solar-pro2")
    parser.add_argument(
        "--log", default="generation_log.txt", help="로그를 저장할 텍스트 파일 경로"
    )
    args = parser.parse_args()

    # 로그 파일 오픈 (아주 단순 텍스트 로그)
    log_f = open(args.log, "w", encoding="utf-8")

    def log_line(msg: str):
        print(msg)
        log_f.write(msg + "\n")
        log_f.flush()

    # 데이터 로드 및 앞 100개만 사용
    df = pd.read_csv(args.input)
    df = df.iloc[:100]

    if "original_sentence" not in df.columns:
        raise ValueError("Input CSV must contain 'original_sentence' column")
    if "id" not in df.columns:
        raise ValueError("Input CSV must contain 'id' column")

    # 클라이언트 생성
    clients = build_clients()
    n_clients = len(clients)

    log_line(f"Model: {args.model}")
    log_line(f"Output: {args.output}")
    log_line(f"✅ 사용할 API 키 개수: {n_clients}개")
    log_line(f"총 처리 대상 행 수: {len(df)}")

    # 결과를 인덱스 위치에 맞게 채우기 위한 버퍼
    results = [None] * len(df)

    # 적당한 동시 요청 개수 설정 (키 개수 × 2 정도)
    max_workers = n_clients * 2 if n_clients > 0 else 1
    log_line(f"max_workers = {max_workers}")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []

        for idx, row in df.iterrows():
            client_idx = idx % n_clients
            client = clients[client_idx]
            log_line(f"[SUBMIT] idx={idx}, id={row['id']}, client_idx={client_idx}")
            future = executor.submit(call_model, idx, row, client, client_idx, args.model)
            futures.append(future)

        # tqdm으로 병렬 작업 진행률 보기
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Generating (parallel)"):
            try:
                idx, _id, orig, ans = fut.result()
                results[idx] = (_id, orig, ans)
                log_line(f"[FINISHED] idx={idx}, id={_id}")
            except Exception as e:
                # 어떤 태스크에서 에러가 났는지 로그
                log_line(f"❌ [ERROR in future] {e}")
                traceback.print_exc()

    # results -> DataFrame 변환
    ids = []
    original_sentence = []
    answer_sentence = []

    for idx, item in enumerate(results):
        if item is None:
            # None이면 스킵 로그도 찍자
            log_line(f"[WARN] idx={idx} 결과 없음 (에러로 인해 스킵되었을 수 있음)")
            continue
        _id, orig, ans = item
        ids.append(_id)
        original_sentence.append(orig)
        answer_sentence.append(ans)

    out_df = pd.DataFrame(
        {
            "id": ids,
            "original_sentence": original_sentence,
            "answer_sentence": answer_sentence,
        }
    )
    out_df.to_csv(args.output, index=False, encoding="utf-8-sig")
    log_line(f"✅ Wrote {len(out_df)} rows to {args.output}")

    log_f.close()


if __name__ == "__main__":
    main()