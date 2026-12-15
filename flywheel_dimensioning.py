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


pressure_data = export_pegged_filtered_ensemble_data(cyl1)
pressure_data = np.roll(pressure_data, 3600)

m_s = fourier_analysis.instant_torque
m_s = np.roll(m_s, 3600)


def compute_resistive_torque(torque_data):
    return np.mean(torque_data)

def compute_pressure_from_torque_Pa(torque, multi_cyl=False):
    if not multi_cyl:
        return torque / (ds.DISPLACEMENT_VD_L/1e3/2)
    if multi_cyl:
        return torque / (4*ds.DISPLACEMENT_VD_L/1e3/2)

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




def plot_torques(crank_angles, instant_torque, resistive_torque):
    resistive_torque = np.zeros(len(instant_torque)) + resistive_torque
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(crank_angles, instant_torque, "", label="instant torque")
    ax.plot(crank_angles, resistive_torque, "--", label="resistive torque")
    ax.set_xlabel("CA° [deg]")
    ax.set_ylabel("Torque [Nm]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_pressures(crank_angles, instant_pressure, resistive_pressure):
    resistive_pressure = np.zeros(len(instant_pressure)) + resistive_pressure
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(crank_angles, instant_pressure/1e5, "", label=r"$p_s$")
    ax.plot(crank_angles, resistive_pressure/1e5, "--", label=r"$p_r$")
    ax.set_xlabel("CA° [deg]")
    ax.set_ylabel("Pressure [bar]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_works(crank_angles, W_s, W_r, delta_W):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(crank_angles, W_s[:-1], "--", label="instant work")
    ax.plot(crank_angles, W_r[:-1], "--", label="resistive work")
    ax.plot(crank_angles, delta_W[:-1], "", label="net work")
    ax.set_xlabel("CA° [deg]")
    ax.set_ylabel("Work [J]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_speed_variation_comparison(crank_angles, omega_no_flywheel, omega_with_flywheel):
    rpm_no_flywheel = 60 * omega_no_flywheel / (2*np.pi)
    rpm_with_flywheel = 60 * omega_with_flywheel / (2*np.pi)

    fig, (ax_no, ax_with) = plt.subplots(2, 1, sharex=True, figsize=(7, 6))
    ax_no.plot(crank_angles, rpm_no_flywheel[:-1], "", label="without flywheel",)
    ax_with.plot(crank_angles, rpm_with_flywheel[:-1], color="orange", linestyle="-", label="with flywheel")
    ax_no.set_xlabel("CA° [deg]")
    ax_with.set_xlabel("CA° [deg]")
    ax_no.set_ylabel("Engine speed [rpm]")
    ax_with.set_ylabel("Engine speed [rpm]")
    ax_no.grid(True, alpha=0.3)
    ax_with.grid(True, alpha=0.3)
    ax_no.legend()
    ax_with.legend()
    fig.tight_layout()
    plt.show()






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


# plot_torques(cyl1["axis"]+360, m_s, m_r)
# plot_pressures(cyl1["axis"]+360, p_s, p_r)
# plot_works(cyl1["axis"]+360, W_s, W_r, delta_W)
# plot_speed_variation_comparison(cyl1["axis"]+360, omega_no_flywheel, omega_with_flywheel)



# RUNNING SECTION - MULTI CYLINDER
m_s_multi = fourier_analysis.combined_instant_torque
m_s_multi = np.roll(m_s_multi, 3600)
m_r_multi = 4 * m_r # since m_r is constant along the entire cycle
p_s_multi = compute_pressure_from_torque_Pa(m_s_multi, multi_cyl=True)
p_r_multi = compute_pressure_from_torque_Pa(m_r_multi, multi_cyl=True)
W_s_multi, W_r_multi, delta_W_multi = compute_W(m_s_multi, m_r_multi)
delta_W_min_multi, delta_W_max_multi = np.min(delta_W_multi), np.max(delta_W_multi)
xsi_multi = compute_xsi(delta_W_min_multi, delta_W_max_multi, W_s_multi)
J_tot_multi = compute_J(delta_W_min_multi, delta_W_max_multi)
J_flywheel_multi = compute_J_flywheel(J_tot_multi, multi_cyl=True)
D_f_multi = compute_flywheel_diam_MM(J_flywheel_multi, 7700)
omega_with_flywheel_multi = compute_instant_omega(delta_W_multi, J_tot_multi)
omega_no_flywheel_multi = compute_instant_omega(delta_W_multi, (J_tot_multi-J_flywheel_multi))



# plot_torques(cyl1["axis"]+360, m_s_multi, m_r_multi)
# plot_pressures(cyl1["axis"]+360, p_s_multi, p_r_multi)
# plot_works(cyl1["axis"]+360, W_s_multi, W_r_multi, delta_W_multi)
# plot_speed_variation_comparison(cyl1["axis"]+360, omega_no_flywheel_multi, omega_with_flywheel_multi)


print(np.max(omega_with_flywheel_multi))