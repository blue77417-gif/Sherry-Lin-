# --- 底部滿版放大看 MA 與目前階段 ---
st.markdown("---")
z_col1, z_col2 = st.columns([3.5, 1.5])
z_col1.subheader(f"🔍 放大看 MA 與目前階段 — {name} {code}（站上 {above_cnt}/8）")
show_zoom = z_col2.checkbox("顯示滿版放大圖", value=True, key="show_zoom_full")

if show_zoom:
    st.caption(
        f"第 {stage} 階段｜最新收盤：{now_p:.2f}（{close.index[-1].strftime('%Y/%m/%d')}）"
        f"｜65MA {ma_now[65]:.1f}｜260MA {ma_now[260]:.1f}"
    )

    fig_z, ax_z = plt.subplots(figsize=(16.5, 6.2), facecolor=bg)
    ax_z.set_facecolor(bg)
    x_idx = np.arange(len(close))
    c_arr = close.values.astype(float)

    b_px, a_px, c_px = preset.get("bac", (now_p * 1.25, now_p, now_p * 0.77))
    b_show = b_px if (0 < b_px <= now_p * 2.0) else now_p * 1.12
    a_show = a_px if (0 < a_px <= now_p * 2.0) else now_p
    c_show = c_px if (c_px > 0 and c_px >= now_p * 0.3) else now_p * 0.85

    y_min_candidates = [np.nanmin(c_arr), c_show]
    y_max_candidates = [np.nanmax(c_arr), b_show]

    for p in plot_ma_periods:
        m_arr = ma_series[p].values.astype(float)
        lw = 1.75 if p in (65, 260) else 1.2
        ax_z.plot(x_idx, m_arr, color=MA_COLORS[p], lw=lw, alpha=0.9, label=f"{p}MA")
        y_min_candidates.append(np.nanmin(m_arr))
        y_max_candidates.append(np.nanmax(m_arr))

    ax_z.plot(x_idx, c_arr, color="#facc15", lw=2.2, zorder=5, label="股價")
    ax_z.scatter([len(close) - 1], [now_p], color="#facc15", edgecolor="white", s=80, zorder=6)

    y_lo = float(np.nanpercentile(y_min_candidates, 1))
    y_hi = float(np.nanpercentile(y_max_candidates, 99))
    pad = max((y_hi - y_lo) * 0.08, 1.0)
    ax_z.set_ylim(y_lo - pad, y_hi + pad)

    tail_len = max(4, int(len(close) * 0.06))
    tail_x = [len(close) - 1, len(close) - 1 + tail_len]
    ax_z.plot(tail_x, [now_p, b_show], color="#f43f5e", lw=2.0, ls="-")
    ax_z.plot(tail_x, [now_p, a_show], color="#e2e8f0", lw=1.6, ls="--")
    ax_z.plot(tail_x, [now_p, c_show], color="#22c55e", lw=2.0, ls="--")
    ax_z.set_xlim(0, len(close) - 1 + tail_len + max(2, int(len(close) * 0.03)))

    ax_z.text(tail_x[-1], b_show, f" B {b_show:.0f}", color="#fb7185", fontsize=10, fontweight="bold", va="center", fontproperties=fp)
    ax_z.text(tail_x[-1], a_show, f" A {a_show:.0f}", color="#e2e8f0", fontsize=10, va="center", fontproperties=fp)
    ax_z.text(tail_x[-1], c_show, f" C {c_show:.0f}", color="#4ade80", fontsize=10, fontweight="bold", va="center", fontproperties=fp)

    tick_pos = np.linspace(0, len(close) - 1, 6, dtype=int)
    ax_z.set_xticks(tick_pos)
    ax_z.set_xticklabels(
        [close.index[i].strftime("%y/%m/%d") for i in tick_pos],
        color="#94a3b8",
        fontsize=9.5,
    )
    ax_z.tick_params(axis="y", colors="#94a3b8", labelsize=9.5)
    ax_z.grid(True, alpha=0.18, color="#475569")
    for sp in ["top", "right"]:
        ax_z.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]:
        ax_z.spines[sp].set_color("#334155")

    leg = ax_z.legend(
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize=9,
        facecolor="#0f172a",
        edgecolor="#334155",
    )
    for txt in leg.get_texts():
        txt.set_color("#e2e8f0")
        if fp is not None:
            txt.set_fontproperties(fp)

    st.pyplot(fig_z, use_container_width=True, clear_figure=True, bbox_inches="tight")
