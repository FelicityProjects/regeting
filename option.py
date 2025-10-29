#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RGTI(리게티 컴퓨팅) 금주 만기 옵션 데이터 추출 & 지표 계산 스크립트

요약
- Yahoo Finance(yfinance)를 통해 옵션 체인 데이터를 받아와서,
  이번 주(미 동부시간 기준) 금요일 만기를 우선 선택(없으면 가장 가까운 향후 만기 사용)하고
  다음의 지표를 계산/요약 출력 + CSV/JSON 저장합니다.

  1) Max Pain (맥스 페인)
     - 만기 시점에 전체 시장(콜/풋 OI 기준)의 총 '고통'(손실) 합이 최소가 되는 행사가(K)를 찾습니다.
       계산 방식(직관): 각 행사가 K별로, 콜 보유자는 max(0, K - S)만큼 손실(또는 기회비용),
       풋 보유자는 max(0, S - K)만큼 손실을 본다고 가정하고, 이를 OI로 가중합하여 총합이
       최소가 되는 K를 선택합니다. (S는 현재가/결제가격 근사)
       ※ 교육용 단순화 버전이며, 실제 시장 메커니즘/결제규칙/배당/금리/유동성·체결가 등은 반영하지 않습니다.
       참고: Max Pain 일반적 설명 및 계산 아이디어. (Investopedia/CFI 등)  # (설명 출처는 아래 주석 참조)

  2) Put/Call OI Ratio (PCR)
     - 풋 OI 합계 / 콜 OI 합계. 1 초과면 풋 포지션(오픈 이자) 비중이 상대적으로 큼.

  3) Expected Move (EM, 기대 변동폭)
     - (a) IV 기반:  EM ≈ Spot × IV × sqrt(T/365)
           여기서 IV는 ATM 옵션의 내재변동성(연율화, yfinance는 1.0=100%), T는 남은 '일수' 근사.
           연율화된 변동성을 일 단위로 환산할 때는 루트 시간 스케일링을 적용합니다.
     - (b) ATM 스트래들 기반: EM ≈ ATM 콜(mid) + ATM 풋(mid)
           실무 관행으로 100% 또는 보수적/경험적 계수 0.85를 곱해 범위 추정에 사용하기도 합니다.
           (데이터 제공사/플랫폼에 따라 85%를 기본으로 쓰는 경우가 있습니다.)

필요 패키지:
- pandas, numpy, yfinance, pytz
설치 예시:
- pip install pandas numpy yfinance pytz

주의/한계:
- yfinance의 옵션/IV 등은 무료 소스 특성상 컬럼/정밀도/시점 일관성이 완벽하지 않을 수 있습니다.
- 본 스크립트는 리서치/학습 용도 예제이며 투자 판단의 근거로 사용하지 마세요.
- IV/EM/Max Pain 등은 시장 상황·체결 유동성·결제 규칙 등에 따라 실제 결과와 다를 수 있습니다.

참고 개념 출처(요약에 근거한 일반적 설명):
- Max Pain 정의/아이디어: Investopedia, CFI 등
- EM(스트래들 85% 관행, 또는 IV·√시간): 데이터 제공사/교육 자료의 설명
"""

import os, math, json, datetime as dt, pytz
import pandas as pd
import numpy as np

# yfinance는 Yahoo Finance 비공식 래퍼입니다.
# - 옵션 만기 목록: Ticker(ticker).options
# - 특정 만기 체인: Ticker(ticker).option_chain(expiry) -> (calls, puts)
try:
    import yfinance as yf
except ImportError:
    raise SystemExit("yfinance가 필요합니다. 설치: pip install yfinance")

# 미국 동부(뉴욕) 시간대. 옵션 만기/캘린더는 통상 거래소 현지 시간을 기준으로 삼습니다.
US_EAST = pytz.timezone("America/New_York")

def this_friday_ny(today_et=None):
    """
    미 동부시간 기준 '이번 주 금요일' 날짜 문자열(YYYY-MM-DD)을 반환합니다.

    매커니즘
    - today_et이 주어지지 않으면 현재 뉴욕 날짜(현지 타임존) 기준으로 계산
    - 월(0)~일(6) 중 금요일은 4이므로, (4 - weekday) % 7 일 뒤가 '이번 주 금요일'
      * 오늘이 금요일이면 0일 뒤 → 오늘(금요일)
      * 주말에도 '다음 금요일'이 아닌 '이번 주의 금요일'로 귀결될 수 있으니,
        실제 만기 선택 로직(choose_expiry)에서 만기 존재 여부를 다시 확인합니다.
    """
    if today_et is None:
        today_et = dt.datetime.now(US_EAST).date()
    weekday = today_et.weekday()  # Mon=0 ... Sun=6
    days_to_fri = (4 - weekday) % 7  # 4 = Friday
    target = today_et + dt.timedelta(days=days_to_fri)
    return target.strftime("%Y-%m-%d")

def choose_expiry(ticker: str, prefer_this_week=True):
    """
    yfinance가 제공하는 해당 티커의 옵션 만기 목록 중에서
    - (기본) '이번 주 금요일' 만기를 우선 선택
    - 없다면 오늘(ET) 이후의 '가장 가까운 향후 만기'를 선택
    - 그래도 없으면(이론상 드묾) 정렬상 첫 번째 만기를 반환

    반환:
    - (선택된 만기 문자열, 전체 만기 리스트)

    유의:
    - Yahoo 데이터 상 만기 문자열 포맷은 'YYYY-MM-DD'
    - 시장/공휴일/상장 이슈로 금주 금요일 만기가 실제로 없을 수 있어 fallback을 둡니다.
    """
    tk = yf.Ticker(ticker)
    expiries = tk.options or []
    if not expiries:
        raise RuntimeError("해당 티커의 옵션 만기 목록을 가져오지 못했습니다.")
    if prefer_this_week:
        fri = this_friday_ny()
        if fri in expiries:
            return fri, expiries
    # fallback: 오늘(ET) 이후의 가장 가까운 만기
    exps_sorted = sorted(expiries, key=lambda s: dt.datetime.strptime(s, "%Y-%m-%d").date())
    for e in exps_sorted:
        d = dt.datetime.strptime(e, "%Y-%m-%d").date()
        if d >= dt.datetime.now(US_EAST).date():
            return e, expiries
    # 모두 과거일 경우(이론상 거의 없음) 첫 번째 반환
    return exps_sorted[0], expiries

def mid_from(row, default_col="lastPrice"):
    """
    주어진 옵션 행(row)에서 '가운데 호가(mid)'를 추정합니다.

    규칙:
    - bid/ask가 모두 유효하면 mid = (bid + ask)/2
    - bid/ask가 없으면 default_col(기본 lastPrice)을 사용
    - 둘 다 없으면 NaN

    이유:
    - 체결가(lastPrice)는 시점의 마지막 체결만 반영(스프레드·유동성에 취약)
    - bid/ask가 있으면 시장의 현재 공정가에 더 가깝게 추정 가능
    """
    bid = row.get("bid", np.nan)
    ask = row.get("ask", np.nan)
    last = row.get(default_col, np.nan)
    if pd.notna(bid) and pd.notna(ask) and (ask > 0) and (bid >= 0):
        return (bid + ask) / 2.0
    return last

def fetch_chain(ticker: str, expiry: str):
    """
    특정 만기의 옵션 체인을 호출하고, 공통 컬럼/파생 컬럼을 표준화합니다.

    처리 내용:
    - impliedVolatility → 'iv' 컬럼(float). yfinance는 1.23 == 123% 스케일을 사용합니다.
    - openInterest 없으면 0으로 채움(일부 종목/만기/오류 케이스 대비)
    - 'mid' 컬럼(위 mid_from 규칙) 계산

    반환:
    - (calls: DataFrame, puts: DataFrame)
    """
    tk = yf.Ticker(ticker)
    ch = tk.option_chain(expiry)
    calls, puts = ch.calls.copy(), ch.puts.copy()

    for df in (calls, puts):
        if "impliedVolatility" in df.columns:
            # yfinance IV: 1.23 = 123%
            df["iv"] = df["impliedVolatility"].astype(float)
        else:
            df["iv"] = np.nan
        if "openInterest" not in df.columns:
            df["openInterest"] = 0
        # 호가 기반 중간가 또는 lastPrice
        df["mid"] = df.apply(mid_from, axis=1)

    return calls, puts

def compute_max_pain(spot: float, calls: pd.DataFrame, puts: pd.DataFrame):
    """
    Max Pain 계산
    - 각 행사가 K에 대해 총 '고통(pain)' = 콜_OI * max(0, K - S) + 풋_OI * max(0, S - K)
      를 계산 후, total_pain이 최소가 되는 행사가를 반환합니다.

    구현 디테일:
    - strike별 OI를 집계(call/put 각각 groupby로 합산) → 공용 인덱스로 결합
    - Index.clip 사용 이슈를 피하기 위해 df.index를 Series로 변환한 뒤 clip(lower=0)을 호출
    - 반환: (k_star: float, pain_df: 계산 테이블 DataFrame)
    """
    call_agg = calls.groupby("strike")["openInterest"].sum().rename("call_oi")
    put_agg  = puts.groupby("strike")["openInterest"].sum().rename("put_oi")

    strikes = sorted(set(call_agg.index).union(put_agg.index))
    df = pd.DataFrame(index=pd.Index(strikes, name="strike"))
    df = df.join(call_agg, how="left").join(put_agg, how="left").fillna(0)

    # S는 '현재가(spot)' 근사. 결제가격과 차이가 날 수 있음(주의).
    dist_up = (df.index.to_series() - float(spot)).clip(lower=0)   # max(0, K - S)
    dist_dn = (float(spot) - df.index.to_series()).clip(lower=0)   # max(0, S - K)

    df["call_pain"] = df["call_oi"] * dist_up
    df["put_pain"]  = df["put_oi"]  * dist_dn
    df["total_pain"] = df["call_pain"] + df["put_pain"]

    k_star = df["total_pain"].idxmin()
    return float(k_star), df

def pick_atm_strike(spot: float, calls: pd.DataFrame, puts: pd.DataFrame):
    """
    ATM(At-The-Money) 행사가 선정 및 해당 콜/풋 행 레코드 반환

    기준:
    - 우선 콜/풋 '둘 다 있는' 행사가들의 교집합에서 spot과 가장 가까운 strike 선택
    - 교집합이 비어 있으면(드문 케이스) 전체(합집합) 중 spot에 가장 가까운 strike 선택
      ※ 이때는 선택한 strike에 콜 또는 풋 중 하나가 없을 수 있으므로,
         아래 iloc[0]에서 IndexError가 날 수 있습니다(데이터 품질/빈 유동성).
         본 함수는 원본 로직(에러 가능성) 그대로 유지하며,
         필요 시 '가장 가까운 콜/풋을 각각 별도 탐색'하는 보강을 고려하세요.

    반환:
    - atm(strike: float), call_row(Series), put_row(Series)
    """
    common = sorted(set(calls["strike"]).intersection(set(puts["strike"])))
    if not common:
        # 교집합이 없으면 전체에서 가장 가까운 것으로 대체(주의: 한쪽이 없을 수 있음)
        common = sorted(set(calls["strike"]).union(set(puts["strike"])))
    atm = min(common, key=lambda k: abs(k - spot))

    # 주의: 아래 두 줄은 '해당 strike에 콜/풋이 모두 존재한다'는 전제입니다.
    # 합집합에서 뽑혔고 한쪽이 비어 있으면 IndexError 가능.
    call_row = calls[calls["strike"] == atm].iloc[0]
    put_row  = puts[puts["strike"] == atm].iloc[0]
    return atm, call_row, put_row

def expected_move_iv(spot: float, iv: float, expiry_date: str, now_et: dt.datetime | None = None):
    """
    IV 기반 EM(기대 변동폭) 계산
    - EM ≈ spot * iv * sqrt(T/365)
      * iv: 연율화(1.0=100%)로 가정 (yfinance 스케일과 일치)
      * T: 만기까지 '일수' 근사(최소 1일)

    유의:
    - 실제로는 거래일수(252) 또는 캘린더데이(365) 중 어떤 기준을 쓰는지 일관성 필요.
      본 스크립트는 단순화를 위해 365일을 사용합니다.
    """
    if now_et is None:
        now_et = dt.datetime.now(US_EAST)
    t_days = max(1, (dt.datetime.strptime(expiry_date, "%Y-%m-%d").date() - now_et.date()).days)
    return spot * iv * math.sqrt(t_days / 365.0), t_days

def expected_move_straddle(call_mid: float, put_mid: float, factor: float = 1.0):
    """
    ATM 스트래들 기반 EM
    - EM ≈ (ATM 콜 mid + ATM 풋 mid) * factor
    - 관행적으로 factor=1.0 또는 0.85를 사용(플랫폼/자료마다 다름).
      0.85는 경험적/보수적 보정치로 널리 소개됩니다.
    """
    return (call_mid + put_mid) * factor

def summarize(ticker="RGTI", out_dir="./out"):
    """
    전체 파이프라인 실행:
      1) 현물가(spot) 스냅샷
      2) 만기 선택(금주 금요일 우선)
      3) 옵션 체인 호출 + 전처리
      4) Max Pain / PCR / ATM / EM(IV, 스트래들) 계산
      5) CSV/JSON 저장 + 콘솔 요약 출력
    """
    os.makedirs(out_dir, exist_ok=True)

    # 1) 현물가(spot)
    # - fast_info.last_price가 가장 빠르며, 없을 경우 1일 히스토리의 종가로 대체
    tk = yf.Ticker(ticker)
    info = tk.fast_info  # 빠른 스냅샷(필드 가용성은 종목마다 다름)
    spot = float(info.get("last_price") or info.get("lastPrice") or 0.0)
    if spot <= 0:
        # 대체 시도: 가장 최근 1일의 종가
        hist = tk.history(period="1d")
        spot = float(hist["Close"].iloc[-1])

    # 2) 만기 선택
    expiry, all_exps = choose_expiry(ticker, prefer_this_week=True)

    # 3) 옵션 체인 호출
    calls, puts = fetch_chain(ticker, expiry)

    # 4) 지표 계산
    # 4-1) Max Pain
    k_star, pain_df = compute_max_pain(spot, calls, puts)

    # 4-2) PCR (OI 합계 기준)
    pcr = (puts["openInterest"].sum() / max(1, calls["openInterest"].sum()))

    # 4-3) ATM 행사가 및 해당 콜/풋 mid/IV
    atm, call_row, put_row = pick_atm_strike(spot, calls, puts)
    call_mid, put_mid = float(call_row["mid"]), float(put_row["mid"])

    # ATM IV 선택: 콜 IV가 NaN이면 풋 IV로 대체
    atm_iv = float(call_row.get("iv") if not pd.isna(call_row.get("iv")) else put_row.get("iv"))

    # 4-4) IV 기반 EM (남은 일수 T도 함께 계산)
    em_iv, t_days = expected_move_iv(spot, atm_iv if atm_iv > 0 else 0.0, expiry)

    # 4-5) 스트래들 기반 EM(계수 1.0, 0.85)
    em_straddle_100 = expected_move_straddle(call_mid, put_mid, 1.0)
    em_straddle_085 = expected_move_straddle(call_mid, put_mid, 0.85)

    # 4-6) 범위(Spot ± EM)
    rng_iv = (spot - em_iv, spot + em_iv)
    rng_st_100 = (spot - em_straddle_100, spot + em_straddle_100)
    rng_st_085 = (spot - em_straddle_085, spot + em_straddle_085)

    # 5) 저장
    # - 체인 원본: calls/puts CSV
    # - pain 곡선: strike index로 저장
    # - 요약: JSON
    calls.to_csv(f"{out_dir}/{ticker}_{expiry}_calls.csv", index=False)
    puts.to_csv(f"{out_dir}/{ticker}_{expiry}_puts.csv", index=False)
    pain_df.to_csv(f"{out_dir}/{ticker}_{expiry}_pain_curve.csv")
    with open(f"{out_dir}/{ticker}_{expiry}_summary.json", "w", encoding="utf-8") as f:
        json.dump({
            "ticker": ticker,
            "spot": spot,
            "expiry": expiry,
            "all_expiries": all_exps,
            "atm_strike": atm,
            "atm_call_mid": call_mid,
            "atm_put_mid": put_mid,
            "atm_iv": atm_iv,
            "days_to_expiry": t_days,
            "max_pain": k_star,
            "put_call_oi_ratio": pcr,
            "expected_move_iv": em_iv,
            "expected_move_iv_range": rng_iv,
            "expected_move_straddle_100": em_straddle_100,
            "expected_move_straddle_100_range": rng_st_100,
            "expected_move_straddle_085": em_straddle_085,
            "expected_move_straddle_085_range": rng_st_085
        }, f, ensure_ascii=False, indent=2)

    # 6) 콘솔 요약 출력
    print("="*72)
    print(f"Ticker: {ticker}")
    print(f"현물가(spot): {spot:.2f}")
    print(f"선택 만기(expiry): {expiry}  (가용 만기 수: {len(all_exps)})")
    print(f"Max Pain: {k_star}")
    print(f"Put/Call OI Ratio: {pcr:.2f}")
    print(f"ATM strike: {atm} | call_mid={call_mid:.2f}, put_mid={put_mid:.2f}, ATM IV={atm_iv:.2%}")
    print(f"만기까지 남은 일수(ET): {t_days}일")
    print("- EM(IV): ±{em:.2f} → [{lo:.2f}, {hi:.2f}]".format(em=em_iv, lo=rng_iv[0], hi=rng_iv[1]))
    print("- EM(Straddle 100%): ±{em:.2f} → [{lo:.2f}, {hi:.2f}]".format(em=em_straddle_100, lo=rng_st_100[0], hi=rng_st_100[1]))
    print("- EM(Straddle 85%): ±{em:.2f} → [{lo:.2f}, {hi:.2f}]".format(em=em_straddle_085, lo=rng_st_085[0], hi=rng_st_085[1]))
    print("="*72)
    print(f"CSV/JSON 저장 경로: {os.path.abspath(out_dir)}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="RGTI 금주 옵션 지표 계산")
    ap.add_argument("--ticker", default="RGTI", help="티커 (기본: RGTI)")
    ap.add_argument("--out", default="./out", help="결과 저장 폴더")
    ap.add_argument("--any-expiry", action="store_true",
                    help="금주 만기가 없으면 가장 가까운 만기 자동 선택(기본 동작).")
    args = ap.parse_args()
    summarize(args.ticker, args.out)