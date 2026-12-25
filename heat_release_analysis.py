import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import steady_state as ss
import data.datasheet_2026 as ds
import imep_calculation



ifile = loadmat("data/ifile_2000FL.mat", simplify_cells=True)["ifile"]
cyl1 = ifile["PCYL1"]
man1 = ifile["PMAN1"]
exh1 = ifile["PEXH1"]
inj1 = ifile["INJ1"]
speed = ifile["SPEED"]


ss_data = ss.data
ensemble_pressure_data = imep_calculation.ensemble_avg_pressure(cyl1)
filtered_pressure_data = imep_calculation.export_pegged_filtered_ensemble_data(cyl1)
cyl_volume_data = imep_calculation.compute_Vx_from_CA(cyl1)


def compute_injector_average(injector):
    return np.average(injector["data"], axis=1)

def compute_SOI_angle(injector_signal, threshold):
    filtered_array = injector_signal > threshold
    return np.flatnonzero(filtered_array)[0] / 10

def compute_EOI_angle(injector_signal, threshold):
    flipped_array = np.flip(injector_signal)
    filtered_flipped_array = flipped_array > threshold
    flipped_index = np.flatnonzero(filtered_flipped_array)[0]
    unflipped_index = 7200 - flipped_index
    return unflipped_index / 10

def compute_gamma(temp_K):
    return 1.338 - 6e-5 * temp_K + 1e-8 * temp_K**2

def compute_R_mix(df):
    R_EGR = ds.CP_EGR * (ds.GAMMA_EGR - 1) / ds.GAMMA_EGR
    R_mix = (df["qm_air"] * ds.R_AIR + df["qm_EGR"] * R_EGR) / (df["qm_air"] + df["qm_EGR"])
    return R_mix[6] # for 2000rpm

def compute_m_mix(df):
    m_air = df["qm_air"] / ds.NUMBER_OF_CYLINDERS / 60 / df["n_engine"] * 2
    m_egr = df["qm_EGR"] / ds.NUMBER_OF_CYLINDERS / 60 / df["n_engine"] * 2
    return(m_air + m_egr)[6]

def compute_T_K(pressure_data, volume_data, ss_data):
    m_mix = compute_m_mix(ss_data)
    R_mix = compute_R_mix(ss_data)
    T = pressure_data * 1e5 * volume_data / m_mix / R_mix
    return T

def compute_dQn(gamma, p, V):
    gamma = gamma.copy()
    p = p.copy()
    V = V.copy()

    p *= 1e5
    dp = np.diff(p)
    dV = np.diff(V)
    gamma = gamma[1:]
    p = p[1:]
    V = V[1:]

    dQn = gamma / (gamma-1) * p * dV + 1 / (gamma-1) * V * dp
    return np.insert(dQn, 0, 0.0)

def compute_Q_cum(dQn, soi_angle):
    dQn = dQn.copy()
    soi_index = int(soi_angle * 10)
    dQn[:soi_index+1] = 0.0
    return np.cumsum(dQn)

def compute_Q_ch():
    m_f_dot = ss.data["qm_fuel"][6] / 4
    m_f = m_f_dot / 60 / 2000 * 2
    return m_f * ds.LHV_FUEL

def compute_x_b(Q_cum):
    return Q_cum / max(Q_cum)

def compute_MFB_angle(x_b, fraction_burned):
    x_b = x_b.copy()
    filtered_array = x_b >= (fraction_burned/100)
    mfb_index = np.flatnonzero(filtered_array)[0]
    mfb_angle = mfb_index / 10
    return mfb_angle

def compute_net_HRR(dQn):
    crank_angle_step = 0.1
    return dQn / crank_angle_step

def compute_SOC_from_MFB_angle(x_b, threshold):
    return compute_MFB_angle(x_b, threshold)

def compute_SOC_from_HRR_angle(hrr, soi_angle):
    soi_index = int(soi_angle*10)
    hrr = hrr.copy()[soi_index:]
    filtered_array = np.diff(np.sign(hrr))
    upwards_crossing_indices = np.where(filtered_array > 0)[0]
    upwards_crossing_angles = (upwards_crossing_indices+1) / 10 + soi_angle
    return upwards_crossing_angles[0] # first upwards crossing after soi

def compute_ID(SOI_angle, SOC_angle):
    return SOC_angle - SOI_angle

def compute_motored_pressure(filtered_pressure_data, cyl_volume_data, soi_angle, gamma_array):
    motored_pressure = filtered_pressure_data.copy()
    volume = cyl_volume_data.copy()
    gamma = gamma_array.copy()
    soi_index = int(soi_angle*10)
    for step in range(soi_index+1, len(motored_pressure)):
            motored_pressure[step] = motored_pressure[step-1] * (volume[step-1] / volume[step])**gamma[step]

    return motored_pressure




def plot_generic(x_data, y_data, log= False):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(x_data+360, y_data, "", label=r"data")
    if log is True: 
        ax.set_yscale("log")
    ax.set_xlim(300, 450)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_HRR(crank_angles, HRR, soi_angle):
    HRR = HRR.copy()
    soi_index = int(soi_angle*10)
    HRR[:soi_index] = 0
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(crank_angles+360, HRR, "", label=r"")
    ax.set_title("Net Heat Release Rate")
    ax.set_xlabel("CA°")
    ax.set_xlim(300, 450)
    ax.set_ylabel(r"$HRR_n$ [J/CA°]")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_injector_signal(crank_angles, injector_signal):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(crank_angles+360, injector_signal, "", label=r"")
    ax.set_title("Ensemble average injector signal")
    ax.set_xlabel("CA°")
    ax.set_xlim(300, 450)
    ax.set_ylabel("Injector Current [A]")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_Q_cum(crank_angles, Q_cum, Q_ch):
    Q_ch = np.full_like(Q_cum, Q_ch)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(crank_angles+360, Q_cum, "", label=r"$Q_{cumulative}$")
    ax.plot(crank_angles+360, Q_ch, "--", label=r"$Q_{ch}$")
    ax.set_title("Heat Release Analysis")
    ax.set_xlabel("CA°")
    ax.set_xlim(300, 450)
    ax.set_ylabel("Released Heat [J]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_x_b(crank_angles, x_b, soi_angle, soc_angle, mfb50_angle):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(crank_angles+360, x_b, "", label=r"$x_{b}$")

    # MFB50
    ax.vlines(mfb50_angle, 0, 0.5, colors="red", linestyles="--")

    ax.annotate(f"MFB50 = {mfb50_angle:.1f}°",
                xy=(mfb50_angle, 0.5),
                xytext=(390, 0.4),
                arrowprops=dict(arrowstyle="->", color="red"),
                color="red")

    # SOI
    ax.annotate(f"SOI = {soi_angle:.1f}°",
                xy=(soi_angle, 0),
                xytext=(305, 0.15),
                arrowprops=dict(arrowstyle="->", color="green"),
                color="green")

    # SOC
    ax.annotate(f"SOC = {soc_angle:.1f}°",
                xy=(soc_angle, 0),
                xytext=(335, 0.25),
                arrowprops=dict(arrowstyle="->", color="darkorange"),
                color="darkorange")

    ax.set_title("Mass Fraction Burned")
    ax.set_xlabel("CA°")
    ax.set_xlim(300, 450)
    ax.set_ylabel(r"$x_b$ [-]")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_in_cylinder_pressures(crank_angles, ensemble_pressure, filtered_pressure, motored_pressure):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(crank_angles+360, ensemble_pressure, "", label="raw")
    ax.plot(crank_angles+360, filtered_pressure, "", label="filtered")
    ax.plot(crank_angles+360, motored_pressure, "", label="motored")
    ax.set_xlim(300, 450)
    ax.set_title("In-cylinder pressure signals")
    ax.set_xlabel("CA° [deg]")
    ax.set_ylabel("Pressure [bar]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()


########################################
########### RUNNING SECTION ############
########################################

m_mix = compute_m_mix(ss_data)
temp_K = compute_T_K(filtered_pressure_data, cyl_volume_data, ss_data)
gamma = compute_gamma(temp_K)
injector_signal_ensemble = compute_injector_average(inj1)
soi_angle = compute_SOI_angle(injector_signal_ensemble, 0.2)
eoi_angle = compute_EOI_angle(injector_signal_ensemble, 0.2)
dQn = compute_dQn(gamma, filtered_pressure_data, cyl_volume_data)
Q_cum = compute_Q_cum(dQn, soi_angle)
Q_ch = compute_Q_ch()
x_b = compute_x_b(Q_cum)
mfb_10_angle = compute_MFB_angle(x_b, 10)
mfb_50_angle = compute_MFB_angle(x_b, 50)
mfb_90_angle = compute_MFB_angle(x_b, 90)
HRR_n = compute_net_HRR(dQn)
soc_angle_mfb = compute_SOC_from_MFB_angle(x_b, 2)
soc_angle_hrr = compute_SOC_from_HRR_angle(HRR_n, soi_angle)
id_angle_mfb = compute_ID(soi_angle, soc_angle_mfb)
id_angle_hrr = compute_ID(soi_angle, soc_angle_hrr)
motored_pressure_array = compute_motored_pressure(filtered_pressure_data, cyl_volume_data, soi_angle, gamma)

print(f"SOI crank angle (from intake TDC): {soi_angle}°")
print(f"EOI crank angle (from intake TDC): {eoi_angle}°")
print(f"SOC crank angle (from intake TDC, using MFB2): {soc_angle_mfb}°")
print(f"SOC crank angle (from intake TDC, using first positive HRR): {soc_angle_hrr}°")
print(f"Ignition Delay CA interval (using MFB2): {id_angle_mfb:.1f}°")
print(f"Ignition Delay CA interval (using first positive HRR): {id_angle_hrr:.1f}°")
print(f"MFB_10 crank angle (from intake TDC): {mfb_10_angle}°")
print(f"MFB_50 crank angle (from intake TDC): {mfb_50_angle}°")
print(f"MFB_90 crank angle (from intake TDC): {mfb_90_angle}°")


# PLOTTING SECTION
plot_injector_signal(cyl1["axis"], injector_signal_ensemble)
plot_Q_cum(cyl1["axis"], Q_cum, Q_ch)
plot_x_b(cyl1["axis"], x_b, soi_angle, soc_angle_hrr, mfb_50_angle) 
plot_HRR(cyl1["axis"], HRR_n, soi_angle)
plot_in_cylinder_pressures(cyl1["axis"], ensemble_pressure_data, filtered_pressure_data, motored_pressure_array)
