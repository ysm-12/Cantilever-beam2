import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# --- 1. 页面基本配置 ---
st.set_page_config(page_title="Cantilever Beam Analysis", layout="wide")
st.title("Cantilever Beam Analysis Module（悬臂梁双点动静分析）")

# --- 2. 初始化 Session State ---
if 'unit_system' not in st.session_state:
    st.session_state.unit_system = 'SI'
if 'num_loads' not in st.session_state:
    st.session_state.num_loads = 2

# --- 3. 顶部控制栏 & 单位设置 ---
col_preset1, col_preset2, _ = st.columns([1, 1, 4])
with col_preset1:
    if st.button("Preset: SI (m, kN)"):
        st.session_state.unit_system = 'SI'
        st.rerun()
with col_preset2:
    if st.button("Preset: US (ft, kips)"):
        st.session_state.unit_system = 'US'
        st.rerun()

# 增加截面模量(W)和惯性矩(I)的单位符号显示
if st.session_state.unit_system == 'SI':
    u_len, u_force, u_moment, u_dist, u_E, u_I, u_W, u_def, u_stress = "m", "kN", "kN·m", "kN/m", "GPa", "m⁴", "m³", "m", "MPa"
else:
    u_len, u_force, u_moment, u_dist, u_E, u_I, u_W, u_def, u_stress = "ft", "kips", "kips·ft", "kips/ft", "ksi", "in⁴", "in³", "in", "ksi"

# --- 4. 界面：梁属性 ---
st.subheader("Beam Geometry (Fixed at Left End)")
col1, col2, col3, col4 = st.columns(4)
L = col1.number_input(f"Length (L) [{u_len}]", min_value=0.1, value=36.0, step=1.0)
E_display = col2.number_input(f"Modulus (E) [{u_E}]", min_value=0.1, value=200.0, step=10.0)

# 【核心修改 1】：将输入框换成宽度 b 和 高度 h
if st.session_state.unit_system == 'SI':
    b_sec = col3.number_input(f"Section Width (b) [{u_len}]", min_value=0.01, value=6.0, step=0.01,
                              help="矩形截面宽度")
    H_sec = col4.number_input(f"Section Height (h) [{u_len}]", min_value=0.01, value=6.0, step=0.01,
                              help="矩形截面高度")
else:
    b_sec = col3.number_input(f"Section Width (b) [{u_len}]", min_value=1.0, value=6.0, step=1.0)
    H_sec = col4.number_input(f"Section Height (h) [{u_len}]", min_value=1.0, value=12.0, step=1.0)

# 【核心修改 2】：自动计算惯性矩 Iz 和 抗弯截面系数 Wz，并展示在界面上
I_z = (b_sec * (H_sec ** 3)) / 12
W_z = (b_sec * (H_sec ** 2)) / 6

st.markdown(
    f"> **Section Properties (Rectangular / 矩形截面属性):** &nbsp;&nbsp; Moment of Inertia $I_z = {I_z:.6f}$ {u_I} &nbsp;&nbsp;|&nbsp;&nbsp; Section Modulus $W_z = {W_z:.6f}$ {u_W}")
st.write("")  # 留点空隙

# --- 5. 界面：载荷与动载参数设置 ---
st.subheader("Applied Loads & Impact Settings")
col_add, col_reset, col_dyn_toggle, col_h, _ = st.columns([1.5, 1.5, 2, 2, 3])
with col_add:
    if st.button("➕ Add Load"):
        st.session_state.num_loads += 1
        st.rerun()
with col_reset:
    if st.button("🔄 Reset Loads"):
        st.session_state.num_loads = 2
        st.rerun()

with col_dyn_toggle:
    st.markdown("<br>", unsafe_allow_html=True)
    enable_dynamic = st.checkbox("⚡ Enable Impact (动载效应)", value=False)

with col_h:
    h_val = st.number_input(f"Drop Height (h) [{u_len}]", min_value=0.0, value=0.01, step=1.0,
                            disabled=not enable_dynamic, help="重物下落高度")

st.markdown(f"**Positive = Downward**")

loads_data = []
for i in range(st.session_state.num_loads):
    c1, c2, c3 = st.columns(3)
    if i == 0:
        default_pos, default_mag = "13.5", "1250"
    elif i == 1:
        default_pos, default_mag = "22.5", "1250"
    else:
        default_pos, default_mag = "", ""

    l_type = c1.selectbox("Type", ["Point Load (↓)", "Distributed Load (↓↓↓)"], key=f"type_{i}")
    pos = c2.text_input(f"Position x ({u_len})", value=default_pos, key=f"pos_{i}")
    mag = c3.text_input(f"Magnitude", value=default_mag, key=f"mag_{i}")
    loads_data.append((l_type, pos, mag))

st.divider()

# --- 6. 核心计算与绘图逻辑 ---
n_pts = 1001
x = np.linspace(0, L, n_pts)
dx = L / (n_pts - 1)

static_point_forces = []
applied_dist = []

try:
    for l_type, s_pos, s_mag in loads_data:
        if not s_pos or not s_mag: continue
        mag = float(s_mag)
        if "Point" in l_type:
            pos = min(float(s_pos), L)
            static_point_forces.append((pos, mag))
        else:
            p1, p2 = map(float, s_pos.split("-")) if "-" in s_pos else (float(s_pos), L)
            applied_dist.append((min(p1, L), min(p2, L), mag))
except ValueError:
    st.warning("⚠️ Please enter valid numbers.")
    st.stop()


def calculate_beam(p_forces, d_loads):
    force_sum = sum(P for pos, P in p_forces) + sum(w * (p2 - p1) for p1, p2, w in d_loads)
    moment_sum = sum(P * pos for pos, P in p_forces) + sum(w * (p2 - p1) * (p1 + p2) / 2 for p1, p2, w in d_loads)

    R_A = force_sum
    M_A = -moment_sum

    V = np.full_like(x, R_A)
    for p1, p2, w in d_loads:
        V[(x >= p1) & (x < p2)] -= w * (x[(x >= p1) & (x < p2)] - p1)
        V[x >= p2] -= w * (p2 - p1)
    for pos, P in p_forces:
        V[x >= pos] -= P

    M = np.zeros_like(x)
    M[0] = M_A
    for i in range(1, len(x)): M[i] = M[i - 1] + (V[i - 1] + V[i]) / 2 * dx

    Slope_EI = np.zeros_like(x)
    for i in range(1, len(x)): Slope_EI[i] = Slope_EI[i - 1] + (M[i - 1] + M[i]) / 2 * dx

    Def_EI = np.zeros_like(x)
    for i in range(1, len(x)): Def_EI[i] = Def_EI[i - 1] + (Slope_EI[i - 1] + Slope_EI[i]) / 2 * dx

    # 替换为算出来的 I_z
    if st.session_state.unit_system == 'SI':
        Y_real = Def_EI / (E_display * 1e6 * I_z)
    else:
        Y_real = Def_EI / (E_display * I_z)

    return R_A, M_A, V, M, Y_real


# ================= 1. 静载荷验算 =================
_, _, _, _, Y_real_st = calculate_beam(static_point_forces, applied_dist)

# ================= 2. 计算动载系数 Kd =================
sum_delta_st = 0
for i, (pos, P) in enumerate(static_point_forces):
    idx = np.argmin(np.abs(x - pos))
    sum_delta_st += np.abs(Y_real_st[idx])

Kd = 1.0
if enable_dynamic and sum_delta_st > 0:
    if st.session_state.unit_system == 'SI':
        h_calc = h_val
    else:
        h_calc = h_val * 12

    Kd = 1 + np.sqrt(1 + 4 * h_calc / sum_delta_st)

# ================= 3. 动载荷计算 =================
dynamic_point_forces = [(pos, P * Kd) for pos, P in static_point_forces]
R_A, M_A, V, M, Y_real = calculate_beam(dynamic_point_forces, applied_dist)

if enable_dynamic and len(static_point_forces) > 0:
    st.info(
        f"**Impact Calculation:** 静挠度总和 $\sum \Delta_{{st}} = {sum_delta_st:.4f}$ {u_def} &nbsp;&nbsp; ➔ &nbsp;&nbsp; **$K_d$ = {Kd:.2f}**")

st.success(
    f"**Wall Reactions (at $x=0$):** Vertical Force $R_A = {R_A:.2f}$ {u_force} (Upward) | Moment $M_A = {M_A:.2f}$ {u_moment}")

# ================= 4. 最大应力计算 =================
M_max_val = np.max(np.abs(M))
if st.session_state.unit_system == 'SI':
    # 公式：最大应力 = M_max / W_z
    # 单位换算：M(kN·m) / W_z(m^3) = kPa。kPa / 1000 = MPa
    max_stress = (M_max_val / W_z) / 1000
else:
    # 公式：最大应力 = (M_max * 12) / W_z
    # 单位换算：M(kips·ft) * 12 = kips·in。kips·in / in^3 = ksi
    max_stress = (M_max_val * 12) / W_z


# --- 7. 绘图函数 ---
def draw_plots():
    fig, axs = plt.subplots(4, 1, figsize=(10, 10), sharex=True, gridspec_kw={'height_ratios': [1, 1.5, 1.5, 1.5]})
    fig.patch.set_facecolor('#ffffff')
    plt.subplots_adjust(hspace=0.3, top=0.95, bottom=0.05, left=0.1, right=0.95)

    ax0 = axs[0]
    title_suffix = f"(Dynamic Factor $K_d = {Kd:.2f}$)" if Kd > 1.0 else "(Static)"
    ax0.set_title(f"Load Diagram {title_suffix}", fontsize=11, fontweight='bold', pad=5)
    ax0.set_ylim(-1.5, 1.5)
    ax0.axis('off')

    beam_L = x[-1]
    ax0.add_patch(Rectangle((0, -0.1), beam_L, 0.2, facecolor='gray', edgecolor='black'))
    ax0.text(0 - 0.5, 0.5, "0", ha='center', fontsize=8, color='red')
    ax0.text(beam_L, 0.5, f"{beam_L}", ha='center', fontsize=8, color='red')

    ax0.plot([0, 0], [-0.5, 0.5], 'k-', lw=4)
    for i in np.linspace(-0.5, 0.5, 10): ax0.plot([0, -0.5], [i, i - 0.1], 'k-', lw=1.5)

    for i, (pos, mag) in enumerate(dynamic_point_forces):
        ax0.annotate('', xy=(pos, 0.1), xytext=(pos, 0.6),
                     arrowprops=dict(facecolor='blue', shrink=0.05, width=1.5, headwidth=4))
        label = f"Pd={mag:.1f}" if Kd > 1.0 else f"P={mag:.1f}"
        ax0.text(pos, 0.7, label, ha='center', color='blue', fontsize=9, fontweight='bold')

    for p1, p2, mag in applied_dist:
        for dp in np.linspace(p1, p2, max(3, int((p2 - p1) / (L / 10)))):
            ax0.annotate('', xy=(dp, 0.1), xytext=(dp, 0.4),
                         arrowprops=dict(facecolor='green', alpha=0.5, width=0.8, headwidth=3))
        ax0.plot([p1, p2], [0.4, 0.4], 'g-', lw=1)
        ax0.text((p1 + p2) / 2, 0.5, f"w={mag}", ha='center', color='green', fontsize=8)

    def plot_diagram(ax, y_data, title, unit, color, fill_color, invert_y=False, extra_info=""):
        ax.plot(x, y_data, color=color, lw=1.5)
        ax.fill_between(x, y_data, 0, color=fill_color, alpha=0.3)
        ax.set_ylabel(unit, fontsize=9)
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.axhline(0, color='black', lw=0.5)
        if invert_y: ax.invert_yaxis()

        idx_max = np.argmax(np.abs(y_data))
        x_max, y_max = x[idx_max], y_data[idx_max]

        offset = max(np.abs(y_data)) * 0.15 if max(np.abs(y_data)) != 0 else 1
        if y_max < 0 and not invert_y: offset = -offset
        if y_max > 0 and invert_y: offset = -offset

        disp_format = "{:.4f}" if "Disp" in unit else "{:.2f}"

        ax.annotate(disp_format.format(y_max), xy=(x_max, y_max), xytext=(x_max, y_max + offset),
                    arrowprops=dict(arrowstyle="->", color=color), color=color, fontweight='bold', fontsize=9,
                    ha='center',
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, alpha=0.8))

        title_text = f"{title}  [Max: {np.max(y_data):.4f}, Min: {np.min(y_data):.4f}]{extra_info}" if "Disp" in unit else f"{title}  [Max: {np.max(y_data):.2f}, Min: {np.min(y_data):.2f}]{extra_info}"
        ax.text(0.02, 1.05, title_text, transform=ax.transAxes, fontsize=10, fontweight='bold')

    plot_diagram(axs[1], V, "Dynamic Shear Force (V)", f"Force ({u_force})", '#1976d2', '#bbdefb')

    stress_text = f"  |  Max Stress: {max_stress:.2f} {u_stress}"
    plot_diagram(axs[2], M, "Dynamic Bending Moment (M)", f"Moment ({u_moment})", '#d32f2f', '#ffcdd2',
                 extra_info=stress_text)

    plot_diagram(axs[3], Y_real, "Dynamic Deflection (w)", f"Disp. ({u_def})", '#388e3c', '#c8e6c9', invert_y=True)
    axs[3].set_xlabel(f"Position x ({u_len})", fontsize=10)

    return fig


st.pyplot(draw_plots())
