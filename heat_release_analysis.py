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
pressure_data = imep_calculation.export_pegged_filtered_ensemble_data(cyl1)
cyl_volume_data = imep_calculation.compute_Vx_from_CA(cyl1)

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
    p *= 1e5
    dp = np.diff(p)
    dV = np.diff(V)
    gamma = gamma[1:]
    p = p[1:]
    V = V[1:]
    return gamma/ (gamma-1) * p * dV + 1 / (gamma-1) * V * dp

def compute_Q_cum(dQn):
    return np.cumsum(dQn)



def plot_generic(x_data, y_data, log= False):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(x_data, y_data, "", label=r"data")
    if log is True: 
        ax.set_yscale("log")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()




# RUNNING SECTION
m_mix = compute_m_mix(ss_data)
temp_K = compute_T_K(pressure_data, cyl_volume_data, ss_data)
gamma = compute_gamma(temp_K)
dQn = compute_dQn(gamma, pressure_data, cyl_volume_data)
Q_cum = compute_Q_cum(dQn)

# PLOTTING SECTION
plot_generic(cyl1["axis"][1:]+360, Q_cum)