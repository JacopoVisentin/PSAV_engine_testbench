import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
import data.datasheet_2026 as ds
from steady_state import export_complete_dataset

ifile = loadmat("data/ifile_2000FL.mat", simplify_cells=True)["ifile"]
cyl1 = ifile["PCYL1"]
man1 = ifile["PMAN1"]
exh1 = ifile["PEXH1"]
inj1 = ifile["INJ1"]
speed = ifile["SPEED"]

steady_state_data = export_complete_dataset()

def compute_Vx_from_CA(cyl):
    theta = np.deg2rad(cyl["axis"])
    V_c = ds.DISPLACEMENT_VD_L / 1e3 / (ds.COMPRESSION_RATIO - 1)
    A_piston = np.pi * (ds.BORE_MM / 1e3)**2 / 4
    crank_radius = ds.STROKE_MM / 1e3 / 2
    rod_length = ds.CONROD_LENGTH_MM / 1e3
    rod_lambda = crank_radius / rod_length
    engine_volume_from_CA = V_c + A_piston * crank_radius * ((1-np.cos(theta)) + 1/rod_lambda * (1 - np.sqrt(1 - rod_lambda**2 * np.sin(theta)**2)))
    return engine_volume_from_CA

def ensemble_avg_pressure(cyl):
    pressure_data_pegged = np.zeros_like(cyl["data"])
    # NB the following indices are only valid for the first cylinder, for other cylinders we would need to add their offset to move the window
    mean_window_start_index = 10 * 175
    mean_window_end_index = 10 * 185 + 1
    for cycle_index in range(100):
        cycle_pressure_raw = cyl["data"][:, cycle_index].copy()
        manifold_pressure = man1["data"][:, cycle_index].copy()
        offset = ((cycle_pressure_raw[mean_window_start_index:mean_window_end_index]).mean() 
                - (manifold_pressure[mean_window_start_index:mean_window_end_index]).mean())
        cycle_pressure_pegged = cycle_pressure_raw - offset
        pressure_data_pegged[:, cycle_index] = cycle_pressure_pegged

    ensemble_avg_pressure = np.array([measurement.mean() for measurement in pressure_data_pegged])
    return ensemble_avg_pressure

def filter_pressure(ensemble_avg_data, rpm):
    encoder_step_deg = 0.1
    fs = (rpm / 60) * 360 / encoder_step_deg
    sos = butter(2, 4000, btype="lowpass", fs=fs, output="sos")
    return sosfiltfilt(sos, ensemble_avg_data)

def compute_imep_net(cyl, pressure_data):
    volume = compute_Vx_from_CA(cyl)
    # Repeat the first point to close the cycle at 720°.
    volume = np.append(volume, volume[0])
    pressure = np.append(pressure_data, pressure_data[0])
    
    W_ind_net = np.trapezoid(pressure, x=volume)
    imep_net = W_ind_net / (ds.DISPLACEMENT_VD_L / 1e3)
    return imep_net

def compute_imep_gross(cyl, pressure_data):
    intake_bdc_index = (180) * 10
    expansion_bdc_index = (540) * 10 +1

    volume = compute_Vx_from_CA(cyl)
    # Repeat the first point to close the cycle at 720°.
    volume = np.append(volume, volume[0])[intake_bdc_index:expansion_bdc_index]
    pressure = np.append(pressure_data, pressure_data[0])[intake_bdc_index:expansion_bdc_index]

    W_ind_gross = np.trapezoid(pressure, x=volume)
    imep_gross = W_ind_gross / (ds.DISPLACEMENT_VD_L / 1e3)
    return imep_gross

def compute_pmep(cyl, pressure_data):
    theta = cyl["axis"] + 360
    theta = np.append(theta, theta[0]) # Repeat the first point to close the cycle at 720°.
    volume = compute_Vx_from_CA(cyl)
    mask = (theta <= 180) | (theta >= 540)
    # Repeat the first point to close the cycle at 720°.
    volume = np.append(volume, volume[0])[mask]
    pressure = np.append(pressure_data, pressure_data[0])[mask]

    W_p = np.trapezoid(pressure, x=volume)
    pmep = W_p / (ds.DISPLACEMENT_VD_L / 1e3)
    return abs(pmep) # normally negative contribution to pressure

def compute_bmep(cyl, pressure_data):
    # index 6 because here we just want the torque at 2000 rpm (7th entry in datasheet)
    return 4 * np.pi * steady_state_data["T_corrected_Nm"][6] / (ds.DISPLACEMENT_TOTAL_L / 1e3) / 1e5

def compute_eta_m(cyl, pressure_data):
    return compute_bmep(cyl, pressure_data) / compute_imep_gross(cyl, pressure_data)

def export_pegged_filtered_ensemble_data(cyl):
    ensemble_avg_pressures = ensemble_avg_pressure(cyl)
    filtered_pressures = filter_pressure(ensemble_avg_pressures, rpm=2000)
    return filtered_pressures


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

def plot_raw_pressures_vs_CA(cyl, pressure_data):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(cyl["axis"]+360, pressure_data[:,:], "")
    ax.set_xlim(300, 450)
    ax.set_title("Raw unpegged in-cylinder pressure vs. CA°")
    ax.set_xlabel("CA° [deg]")
    ax.set_ylabel(r"Raw pressure $p_{\mathrm{raw}}$ [bar]")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_raw_pressures_vs_Vol(cyl, pressure_data):
    V_x = compute_Vx_from_CA(cyl)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(V_x * 1e6, pressure_data[:,:], "")
    ax.set_title("Raw unpegged in-cylinder pressure vs. Volume")
    ax.set_xlabel(r"Volume [$cm^3$]")
    ax.set_ylabel(r"Raw pressure $p_{\mathrm{raw}}$ [bar]")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_ensemble_pressure_vs_CA(cyl, pressure_data, log = False):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(cyl["axis"]+360, pressure_data, "", label=r"$p_{g}$")
    if log is True: 
        ax.set_yscale("log")
        ax.set_ylim(1, 1e3)
    ax.set_xlim(300, 450)
    ax.set_title("Ensemble Pressure vs. CA°")
    ax.set_xlabel("CA° [deg]")
    ax.set_ylabel("Ensemble Pressure [bar]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_ensemble_pressure_vs_Vol(cyl, pressure_data, loglog = False):
    V_x = compute_Vx_from_CA(cyl)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(V_x * 1e6, pressure_data, "", label=r"$p_{g}$")
    if loglog is True: 
        ax.set_yscale("log")
        ax.set_xscale("log")
    ax.set_title("Ensemble Pressure vs. Volume")
    ax.set_xlabel(r"Volume [$cm^3$]")
    ax.set_ylabel("Ensemble Pressure [bar]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_filtered_ensemble_pressure_vs_CA(cyl, pressure_data, log = False):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(cyl["axis"]+360, pressure_data, "", label=r"$p_{g}$")
    if log is True: 
        ax.set_yscale("log")
        ax.set_ylim(1, 1e3)
    ax.set_xlim(300, 450)
    ax.set_title("Filtered Ensemble Pressure vs. CA°")
    ax.set_xlabel("CA° [deg]")
    ax.set_ylabel("Pressure [bar]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_filtered_ensemble_pressure_vs_Vol(cyl, pressure_data, loglog = False):
    V_x = compute_Vx_from_CA(cyl)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(V_x * 1e6, pressure_data, "", label=r"$p_{g}$")
    if loglog is True: 
        ax.set_yscale("log")
        ax.set_xscale("log")
    ax.set_title("Filtered Ensemble Pressure vs. Volume")
    ax.set_xlabel(r"Volume [$cm^3$]")
    ax.set_ylabel("Pressure [bar]")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()


########################################
########### RUNNING SECTION ############
########################################

ensemble_avg_pressures = ensemble_avg_pressure(cyl1)
filtered_pressures = filter_pressure(ensemble_avg_pressures, rpm=2000)
imep_gross = compute_imep_gross(cyl1, filtered_pressures)
imep_net = compute_imep_net(cyl1, filtered_pressures)
pmep = compute_pmep(cyl1, filtered_pressures)
bmep = compute_bmep(cyl1, filtered_pressures)
eta_m = compute_eta_m(cyl1, filtered_pressures)


plot_raw_pressures_vs_CA(cyl1, cyl1["data"])
plot_raw_pressures_vs_Vol(cyl1, cyl1["data"])

plot_ensemble_pressure_vs_CA(cyl1, ensemble_avg_pressures, log=False)
plot_ensemble_pressure_vs_CA(cyl1, ensemble_avg_pressures, log=True)
plot_ensemble_pressure_vs_Vol(cyl1, ensemble_avg_pressures, loglog=False)
plot_ensemble_pressure_vs_Vol(cyl1, ensemble_avg_pressures, loglog=True)

plot_filtered_ensemble_pressure_vs_CA(cyl1, filtered_pressures, False)
plot_filtered_ensemble_pressure_vs_CA(cyl1, filtered_pressures, True)
plot_filtered_ensemble_pressure_vs_Vol(cyl1, filtered_pressures, False)
plot_filtered_ensemble_pressure_vs_Vol(cyl1, filtered_pressures, True)

print("imep gross: ", imep_gross, "[bar]")
print("imep net", imep_net, "[bar]")
print("pmep", pmep, "[bar]")
print("bmep", bmep, "[bar]")
print("eta_m", eta_m, "[-]")
