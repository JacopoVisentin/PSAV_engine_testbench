import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.integrate import cumulative_trapezoid
import data.datasheet_2026 as ds
import steady_state as ss
from imep_calculation import export_pegged_filtered_ensemble_data
import fourier_analysis


ifile = loadmat("data/ifile_2000FL.mat", simplify_cells=True)["ifile"]
cyl1 = ifile["PCYL1"]
man1 = ifile["PMAN1"]
exh1 = ifile["PEXH1"]
inj1 = ifile["INJ1"]
speed = ifile["SPEED"]


m_s = fourier_analysis.instant_torque
m_s = np.roll(m_s, 3600)


def compute_resistive_torque(torque_data):
    return np.mean(torque_data)

def compute_pressure_from_torque_Pa(torque):
    return torque / (ds.DISPLACEMENT_VD_L/1e3/2)

def compute_W(m_s, m_r):
    m_s = np.append(m_s, m_s[0])
    m_r = np.full(m_s.shape, m_r)
    dx = np.deg2rad(0.1)
    W_s = cumulative_trapezoid(m_s, dx=dx, initial=0)
    W_r = cumulative_trapezoid(m_r, dx=dx, initial=0)
    delta_W = W_s - W_r
    return W_s, W_r, delta_W

def compute_xsi(delta_W_min, delta_W_max, W_s):
    return (delta_W_max - delta_W_min) / W_s[-1]

def compute_J(delta_W_min, delta_W_max):
    omega_avg = 2*np.pi*2000/60
    delta_omega = 0.01 * omega_avg # -> allowable max irregularity = 1%
    return (delta_W_max - delta_W_min) / omega_avg / delta_omega

def compute_J_flywheel(J_net, multi_cyl=False):
    if not multi_cyl:
        J_eng = ds.ROTATING_MASS_KG * (ds.STROKE_MM/2/1e3)**2
        return J_net - J_eng
    if multi_cyl:
        J_eng = 4 * ds.ROTATING_MASS_KG * (ds.STROKE_MM/2/1e3)**2
        return J_net - J_eng     

def compute_flywheel_diam_MM(J_flywheel, rho_flywheel):
    return (J_flywheel / 2/np.pi / rho_flywheel * 640)**(1/5) * 1e3

def compute_instant_omega(delta_W, J):
    omega_0 = 2*np.pi*2000/60
    return np.sqrt(omega_0**2 + 2 * delta_W / J)

def check_flywheel_diameter(D_f):
    D_min = 2 * ds.STROKE_MM
    D_max = 5 * ds.STROKE_MM

    if D_f > D_max:
        print(">>> Diameter too large. Consider a different cross-section.\n")
    elif D_f < D_min:
        print(">>> Diameter too small. Consider reducing flywheel width.\n")
    else:
        print(">>> Flywheel diameter within design limits.\n")




def plot_torques(crank_angles, instant_torque, resistive_torque):
    resistive_torque = np.zeros(len(instant_torque)) + resistive_torque
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_title("Shaft and Resistant Torque")
    ax.plot(crank_angles+360, instant_torque, "", label="instant torque")
    ax.plot(crank_angles+360, resistive_torque, "--", label="resistive torque")
    ax.set_xlabel("CA° [deg]")
    ax.set_xticks([0, 90, 180, 270, 360, 450, 540, 630, 720])
    ax.set_ylabel("Torque [Nm]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_pressures(crank_angles, instant_pressure, resistive_pressure):
    resistive_pressure = np.zeros(len(instant_pressure)) + resistive_pressure
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_title("Tangential and Resistant Pressure")
    ax.plot(crank_angles+360, instant_pressure/1e5, "", label=r"Tangential pressure $p_s$")
    ax.plot(crank_angles+360, resistive_pressure/1e5, "--", label=r"Resistive tangential pressure $p_r$")
    ax.set_xlabel("CA° [deg]")
    ax.set_xticks([0, 90, 180, 270, 360, 450, 540, 630, 720])
    ax.set_ylabel("Pressure [bar]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_works(crank_angles, W_s, W_r, delta_W):
    v_d = ds.DISPLACEMENT_VD_L/1e3
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_title("Normalized Work")
    ax.plot(crank_angles+360, W_s[:-1] / v_d / 1e5, "--", label="normalized instant work")
    ax.plot(crank_angles+360, W_r[:-1] / v_d / 1e5, "--", label="normalized resistive work")
    ax.plot(crank_angles+360, delta_W[:-1] / v_d / 1e5, "", label="normalized net work")
    ax.set_xlabel("CA° [deg]")
    ax.set_xticks([0, 90, 180, 270, 360, 450, 540, 630, 720])
    ax.set_ylabel("Effective Pressure [bar]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_delta_work(crank_angles, delta_W):
    x = crank_angles + 360
    y = delta_W[:-1]

    idx_min = np.argmin(y)
    idx_max = np.argmax(y)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_title("Work Difference")
    ax.plot(x, y, label=r"$\Delta W$")

    ax.set_xlabel("CA° [deg]")
    ax.set_ylabel(r"$\Delta W$ [J]")
    ax.set_xticks(np.arange(0, 721, 90))
    ax.set_xlim(0, 720)

    for idx in [idx_min, idx_max]:
        ax.scatter(x[idx], y[idx],
                   color="firebrick", s=25, zorder=5)

        ax.hlines(
            y[idx], 0, x[idx],
            color="firebrick",
            linestyle="--",
            linewidth=1
        )

        ax.annotate(
            f"{y[idx]:.2f} J",
            xy=(0, y[idx]),
            xycoords=ax.get_yaxis_transform(),
            xytext=(8, 5),
            textcoords="offset points",
            ha="left",
            va="bottom",
            color="firebrick",
            fontsize=10
        )

    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_pressures_work_normalized(crank_angles, instant_pressure, resistive_pressure, W_s, W_r):
    V_d = ds.DISPLACEMENT_VD_L / 1e3
    W_s_norm = W_s / V_d / 1e5
    W_r_norm = W_r / V_d / 1e5
    resistive_pressure = np.full_like(instant_pressure, resistive_pressure)
    
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.set_title("Pressure and Normalized Work")
    ax.plot(crank_angles+360, instant_pressure/1e5, "", label=r"$p_s$")
    ax.plot(crank_angles+360, resistive_pressure/1e5, "", label=r"$p_r$")
    ax.plot(crank_angles+360, W_s_norm[:-1], "", label="normalised work")
    ax.plot(crank_angles+360, W_r_norm[:-1], "", label="normalised resistive work")
    ax.set_xlabel("CA° [deg]")
    ax.set_xticks([0, 90, 180, 270, 360, 450, 540, 630, 720])
    ax.set_ylabel("Pressure [bar]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()   

def plot_speed_variation_comparison(crank_angles, omega_no_flywheel, omega_with_flywheel):
    rpm_no_flywheel = 60 * omega_no_flywheel / (2*np.pi)
    rpm_with_flywheel = 60 * omega_with_flywheel / (2*np.pi)

    fig, (ax_no, ax_with) = plt.subplots(2, 1, sharex=True, figsize=(7, 6))
    ax_no.set_title("Crankshaft Speed Variations")
    ax_no.plot(crank_angles+360, rpm_no_flywheel[:-1], "", label="without flywheel",)
    ax_with.plot(crank_angles+360, rpm_with_flywheel[:-1], color="orange", linestyle="-", label="with flywheel")
    ax_no.set_xlabel("CA° [deg]")
    ax_no.set_xticks([0, 90, 180, 270, 360, 450, 540, 630, 720])
    ax_with.set_xlabel("CA° [deg]")
    ax_with.set_xticks([0, 90, 180, 270, 360, 450, 540, 630, 720])
    ax_no.set_ylabel("Engine speed [rpm]")
    ax_with.set_ylabel("Engine speed [rpm]")
    ax_no.grid(True, alpha=0.3)
    ax_with.grid(True, alpha=0.3)
    ax_no.legend()
    ax_with.legend()
    fig.tight_layout()
    plt.show()






########################################
########### RUNNING SECTION ############
########################################

# RUNNING SECTION - SINGLE CYLINDER
m_r = compute_resistive_torque(m_s)
p_s = compute_pressure_from_torque_Pa(m_s)
p_r = compute_pressure_from_torque_Pa(m_r)
W_s, W_r, delta_W = compute_W(m_s, m_r)
delta_W_min, delta_W_max = np.min(delta_W), np.max(delta_W)
xsi = compute_xsi(delta_W_min, delta_W_max, W_s)
J_tot = compute_J(delta_W_min, delta_W_max)
J_flywheel = compute_J_flywheel(J_tot)
D_f = compute_flywheel_diam_MM(J_flywheel, 7700)
omega_with_flywheel = compute_instant_omega(delta_W, J_tot)
omega_no_flywheel = compute_instant_omega(delta_W, (J_tot-J_flywheel))



print(f"Single cylinder dynamic irregularity: {xsi:.3f}")
print(f"Single cylinder delta_W: delta_W_min = {delta_W_min:.3f} [J] \t delta_W_max = {delta_W_max:.3f} [J]")
print(f"Single cylinder total rotational inertia: J_tot = {J_tot:.3f} [kgm²]")
print(f"Single cylinder flywheel diameter: D_f = {D_f:.3f} [mm]")
check_flywheel_diameter(D_f)

plot_torques(cyl1["axis"], m_s, m_r)
plot_pressures(cyl1["axis"], p_s, p_r)
plot_pressures_work_normalized(cyl1["axis"], p_s, p_r, W_s, W_r)
plot_delta_work(cyl1["axis"], delta_W)
plot_works(cyl1["axis"], W_s, W_r, delta_W)
plot_speed_variation_comparison(cyl1["axis"], omega_no_flywheel, omega_with_flywheel)



# RUNNING SECTION - MULTI CYLINDER
m_s_multi = fourier_analysis.combined_instant_torque
m_s_multi = np.roll(m_s_multi, 3600)
m_r_multi = 4 * m_r # since m_r is constant along the entire cycle
p_s_multi = compute_pressure_from_torque_Pa(m_s_multi)
p_r_multi = compute_pressure_from_torque_Pa(m_r_multi)
W_s_multi, W_r_multi, delta_W_multi = compute_W(m_s_multi, m_r_multi)
delta_W_min_multi, delta_W_max_multi = np.min(delta_W_multi), np.max(delta_W_multi)
xsi_multi = compute_xsi(delta_W_min_multi, delta_W_max_multi, W_s_multi)
J_tot_multi = compute_J(delta_W_min_multi, delta_W_max_multi)
J_flywheel_multi = compute_J_flywheel(J_tot_multi, multi_cyl=True)
D_f_multi = compute_flywheel_diam_MM(J_flywheel_multi, 7700)
omega_with_flywheel_multi = compute_instant_omega(delta_W_multi, J_tot_multi)
omega_no_flywheel_multi = compute_instant_omega(delta_W_multi, (J_tot_multi-J_flywheel_multi))



print(f"Multicylinder dynamic irregularity: {xsi_multi:.3f}")
print(f"Multicylinder delta_W: delta_W_min = {delta_W_min_multi:.3f} [J] \t delta_W_max = {delta_W_max_multi:.3f} [J]")
print(f"Multicylinder total rotational inertia: J_tot = {J_tot_multi:.3f} [kgm²]")
print(f"Multicylinder flywheel diameter: D_f = {D_f_multi:.3f} [mm]")
check_flywheel_diameter(D_f_multi)

plot_torques(cyl1["axis"], m_s_multi, m_r_multi)
plot_pressures(cyl1["axis"], p_s_multi, p_r_multi)
plot_pressures_work_normalized(cyl1["axis"], p_s_multi, p_r_multi, W_s_multi, W_r_multi)
plot_delta_work(cyl1["axis"], delta_W_multi)
plot_works(cyl1["axis"], W_s_multi, W_r_multi, delta_W_multi)
plot_speed_variation_comparison(cyl1["axis"], omega_no_flywheel_multi, omega_with_flywheel_multi)
