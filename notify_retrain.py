"""
notify_retrain.py
------------------
Le report.json (gerado pelo train_walkforward.py) e manda um resumo do
retreino semanal pro Telegram. Usado pelo workflow do GitHub Actions
(.github/workflows/weekly-retrain.yml), mas tambem pode ser rodado a mao.

Variaveis de ambiente necessarias:
    TELEGRAM_TOKEN, TELEGRAM_CHAT_ID

Uso:
    python notify_retrain.py
"""

import json
import os
from pathlib import Path

import requests

TOKEN = os.environ.get("TELEGRAM_TOKEN")
CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")


def build_message() -> str:
    report_path = Path("report.json")
    if not report_path.exists():
        return "⚠️ <b>Retreino semanal falhou</b>\nreport.json não foi gerado."

    r = json.loads(report_path.read_text())
    breakeven = r["breakeven_winrate"]

    linhas = [
        "🔄 <b>Retreino semanal concluído</b>",
        f"Amostras OOS: {r['n_oos']:,} ({r['folds']} folds)",
        f"AUC: {r['auc']:.4f}",
        f"Breakeven (payout {r['payout']:.0%}): {breakeven:.2%}",
        "",
        "<b>thr | cobertura | winrate | EV/trade</b>",
    ]
    for t in r["thresholds"]:
        flag = " ✅" if t["ev_por_trade"] > 0 else ""
        linhas.append(
            f"{t['threshold']:.2f} | {t['cobertura']:.1%} | "
            f"{t['winrate']:.1%} | {t['ev_por_trade']:+.4f}{flag}"
        )
    alt = r.get("alternativa")
    if alt:
        def at(th, thr=0.53):
            t = [x for x in th if abs(x["threshold"] - thr) < 1e-9]
            return t[0] if t else None
        a, b = at(r["thresholds"]), at(alt["thresholds"])
        if a and b and "ev_dia" in a:
            linhas += ["", "<b>Calibração @0.53 (walk-forward)</b>",
                       f"{r.get('calibracao')}: {a['sinais_dia']:.0f}/dia, CALL {a['pct_call']:.0%}, EV/dia {a['ev_dia']:+.2f} ← usada",
                       f"{alt['calibracao']}: {b['sinais_dia']:.0f}/dia, CALL {b['pct_call']:.0%}, EV/dia {b['ev_dia']:+.2f}"]
    mf = r.get("modelo_final")
    if mf:
        ok = mf["platt_slope"] > 0.2 and mf["p_max"] - mf["p_min"] >= 0.05
        linhas += [
            "",
            f"<b>Modelo publicado</b> {'✅' if ok else '⚠️'}",
            f"Árvores: {mf['arvores']} | slope Platt: {mf['platt_slope']:.3f}",
            f"p na calibração: {mf['p_min']:.3f} – {mf['p_max']:.3f}",
            f"Sinais esperados @{mf['cobertura_thr']}: {mf['cobertura_calib']:.1%} das velas "
            f"(~{mf['cobertura_calib'] * 96:.0f}/dia)",
            f"Calibração: {mf.get('calibracao', 'sigmoid')} | CALL {mf.get('pct_call_calib', 0):.0%} / PUT {1 - mf.get('pct_call_calib', 0):.0%}",
        ]
    return "\n".join(linhas)


def main():
    msg = build_message()
    print(msg)

    if not TOKEN or not CHAT_ID:
        print("\n[aviso] TELEGRAM_TOKEN/TELEGRAM_CHAT_ID não configurados — "
              "notificação não enviada.")
        return

    resp = requests.post(
        f"https://api.telegram.org/bot{TOKEN}/sendMessage",
        data={"chat_id": CHAT_ID, "text": msg, "parse_mode": "HTML"},
        timeout=15,
    )
    print(f"\n[telegram] status={resp.status_code} resp={resp.text[:200]}")


if __name__ == "__main__":
    main()
