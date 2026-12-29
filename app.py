import plotly.graph_objects as go

# --- 手機可雙手縮放的主圖（Plotly） ---
fig_p = go.Figure()

stage_defs = [
    (0, 1, "① 初升段（起）", "rgba(45, 212, 191, 0.14)", "#2dd4bf", "起點試探／估值先動"),
    (1, 2, "② 主升段（承）", "rgba(251, 113, 133, 0.14)", "#fb7185", "拉回承接／EPS 跟上"),
    (2, 3, "③ 末升段（轉）", "rgba(96, 165, 250, 0.14)", "#60a5fa", "高檔震盪／估值消化"),
    (3, 4, "④ 空頭（合）", "rgba(167, 139, 250, 0.14)", "#a78bfa", "回檔整理／等待新底"),
]

for x0, x1, st_lbl, fill_c, line_c, sub_txt in stage_defs:
    is_cur = (x0 + 1) == stage
    fig_p.add_vrect(
        x0=x0, x1=x1,
        fillcolor=fill_c.replace("0.14", "0.24" if is_cur else "0.08"),
        layer="below", line_width=0,
    )
    fig_p.add_vline(x=x0, line_width=1, line_color="#1e293b")
    fig_p.add_annotation(
        x=x0 + 0.04, y=1.03, xref="x", yref="y",
        text=f"<b>{st_lbl}</b><br><span style='font-size:11px;color:#cbd5e1'>{sub_txt}</span>",
        showarrow=False, xanchor="left", yanchor="top",
        font=dict(color=line_c, size=13), align="left",
    )

splits = np.array_split(np.arange(len(c_vals)), 4)
lo, hi = np.quantile(c_vals, 0.01), np.quantile(c_vals, 0.99)
span = hi - lo if hi != lo else 1.0

stage_tags = []
for i, idx in enumerate(splits):
    if len(idx) == 0:
        stage_tags.append("無資料")
        continue
    seg_vals = c_vals[idx]
    seg_min, seg_max, seg_end = float(np.min(seg_vals)), float(np.max(seg_vals)), float(seg_vals[-1])
    x_seg = np.linspace(i + 0.06, i + 0.94, len(seg_vals))
    y_seg = 0.16 + 0.46 * np.clip((seg_vals - lo) / span, 0.0, 1.0)

    if show_ma_overlay:
        for p in plot_ma_periods:
            m_seg = ma_series[p].values.astype(float)[idx]
            y_m = 0.16 + 0.46 * np.clip((m_seg - lo) / span, 0.0, 1.0)
            fig_p.add_trace(go.Scatter(
                x=x_seg, y=y_m, mode="lines", name=f"{p}MA",
                line=dict(color=MA_COLORS[p], width=1.1),
                opacity=0.65, showlegend=(i == 0),
                hovertemplate=f"{p}MA: %{{customdata:.1f}}<extra></extra>",
                customdata=m_seg,
            ))

    fig_p.add_trace(go.Scatter(
        x=x_seg, y=y_seg, mode="lines", name="股價" if i == 0 else None,
        showlegend=(i == 0),
        line=dict(color="#facc15", width=2.4),
        customdata=seg_vals,
        hovertemplate="股價: %{customdata:.1f}<extra></extra>",
    ))

    if i == 0:
        tag = f"初升 → {seg_min:.0f} ～ {seg_max:.0f}"
    elif i == 1:
        tag = f"主升 → {seg_min:.0f} ～ {seg_max:.0f}"
    elif i == 2:
        tag = f"末升 高 {seg_max:.0f} / 終 {seg_end:.0f}"
    else:
        tag = f"空頭/整理 {seg_min:.0f} ～ {seg_max:.0f}"
    stage_tags.append(tag)

    fig_p.add_annotation(
        x=i + 0.50, y=0.73, text=tag, showarrow=False,
        font=dict(color="#f8fafc", size=11),
        bgcolor="#0f172a", bordercolor="#334155", borderwidth=1, borderpad=4,
    )

# EPS 與本益比輔助線
x_eps = np.linspace(0.08, 3.92, 120)
if len(eps_s) >= 2:
    rec = eps_s.tail(6).values
    ei = np.interp(np.linspace(0, 1, len(x_eps)), np.linspace(0, 1, len(rec)), rec)
    en = np.full_like(ei, 0.5) if ei.max() == ei.min() else (ei - ei.min()) / (ei.max() - ei.min())
    y_eps = np.clip(0.14 + 0.32 * en, 0.10, 0.52)
else:
    y_eps = 0.14 + 0.24 * np.sin(np.linspace(0, np.pi, len(x_eps)))

y_pe = 0.13 + 0.28 * np.exp(-((x_eps - 1.8) ** 2) / 2.2)
fig_p.add_trace(go.Scatter(x=x_eps, y=y_eps, mode="lines", name="EPS", line=dict(color="#60a5fa", width=2, dash="dash"), opacity=0.85))
fig_p.add_trace(go.Scatter(x=x_eps, y=y_pe, mode="lines", name="本益比", line=dict(color="#e879f9", width=2, dash="dot"), opacity=0.85))

# 現在位置與 B / A / C（箭頭在數字前）
cur_x = (stage - 1) + 0.80
y_now = float(0.16 + 0.46 * np.clip((now_p - lo) / span, 0.0, 1.0))
fig_p.add_vline(x=cur_x, line_width=1.5, line_dash="dot", line_color="#cbd5e1")
fig_p.add_trace(go.Scatter(x=[cur_x], y=[y_now], mode="markers", name="現在位置", marker=dict(size=12, color="#facc15", line=dict(color="white", width=2))))
fig_p.add_annotation(x=cur_x, y=0.83, text=f"現在 {now_p:.0f}", showarrow=False, font=dict(color="#090f1d", size=11), bgcolor="white", borderpad=4)

b_px, a_px, c_px = scene[:3] if scene else (now_p * 1.15, now_p, max(trough_p, now_p * 0.75))
b_pct, c_pct = (b_px / now_p - 1) * 100, (c_px / now_p - 1) * 100
x_fut = np.linspace(cur_x, min(3.92, cur_x + 0.48), 25)
yb = float(np.clip(y_now + b_pct / 100 * 0.35, 0.45, 0.78))
ya = float(np.clip(y_now, 0.25, 0.66))
yc = float(np.clip(y_now + c_pct / 100 * 0.35, 0.12, 0.44))

for y_t, col, dash_s, lbl, bg_c in [
    (yb, "#fb7185", "solid", f"B  ▲ {b_px:.0f} ({b_pct:+.0f}%)", "#881337"),
    (ya, "#e2e8f0", "dash", f"A  ─ {a_px:.0f} (持平)", "#1e293b"),
    (yc, "#34d399", "solid", f"C  ▼ {c_px:.0f} ({c_pct:+.0f}%)", "#064e3b"),
]:
    fig_p.add_trace(go.Scatter(x=x_fut, y=np.linspace(y_now, y_t, len(x_fut)), mode="lines", showlegend=False, line=dict(color=col, width=2.5, dash=dash_s)))
    fig_p.add_annotation(x=min(3.97, x_fut[-1] + 0.02), y=y_t, text=lbl, showarrow=False, xanchor="right", font=dict(color="white", size=10.5), bgcolor=bg_c, bordercolor=col, borderwidth=1, borderpad=3)

fig_p.update_layout(
    title=f"{code} {name}（線＋財＋數據）[{src}]",
    paper_bgcolor="#090f1d", plot_bgcolor="#090f1d",
    font=dict(color="#e2e8f0"),
    height=540,
    margin=dict(l=20, r=20, t=75, b=35),
    xaxis=dict(range=[0, 4], showgrid=False, tickvals=[0.5, 1.5, 2.5, 3.5], ticktext=["① 初升段", "② 主升段", "③ 末升段", "④ 空頭"]),
    yaxis=dict(range=[-0.02, 1.10], showticklabels=False, showgrid=False),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    dragmode="pan",
)

st.plotly_chart(
    fig_p,
    use_container_width=True,
    config={"scrollZoom": True, "displayModeBar": True, "responsive": True},
)
