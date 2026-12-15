import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
import data.datasheet_2026 as ds
import steady_state as ss
from imep_calculation import export_pegged_filtered_ensemble_data

ifile = loadmat("data/ifile_2000FL.mat", simplify_cells=True)["ifile"]
cyl1 = ifile["PCYL1"]
man1 = ifile["PMAN1"]
exh1 = ifile["PEXH1"]
inj1 = ifile["INJ1"]
speed = ifile["SPEED"]


pressure_data = export_pegged_filtered_ensemble_data(cyl1)
# print(len(pressure_data))


def compute_FFT(filtered_pressure_data):
    fourier_coeffs = np.fft.rfft(filtered_pressure_data)
    return fourier_coeffs

def scale_FFT_coeffs(FFT_coeffs):
    coeff_amplitudes = np.abs(FFT_coeffs)
    scaled_coeffs = coeff_amplitudes/7200
    (scaled_coeffs[1:-1]) *= 2
    return scaled_coeffs

def fourier_approx(fft_coeffs_raw, k_index, original_pressures):
    fft_coeffs_raw[(k_index+1):] = 0
    pressure_approx = np.fft.irfft(fft_coeffs_raw, n=len(original_pressures))
    return pressure_approx

def compute_instant_torque(cyl, filtered_pressure_data, rpm, ):
    relative_piston_pressure = filtered_pressure_data - (ss.data["p_baro"][6] / 1e3)
    f_g = 1e5 * relative_piston_pressure * np.pi * (ds.BORE_MM / 1e3)**2 / 4

    theta = np.deg2rad(cyl["axis"])
    rod_lambda = (ds.STROKE_MM/1e3/2) / (ds.CONROD_LENGTH_MM/1e3)
    beta = np.arcsin(rod_lambda * np.sin(theta))
    piston_acceleration = (2 * np.pi * rpm/60)**2 * (ds.STROKE_MM/1e3/2) * (np.cos(theta) + rod_lambda * np.cos(2*theta) / np.cos(beta))
    f_i = -1 * ds.RECIPROCATING_MASS_KG * piston_acceleration
    f_net = (f_g + f_i) / np.cos(beta)
    f_t = f_net * np.sin(theta + beta)
    m_s = f_t * (ds.STROKE_MM/1e3/2)
    
    return m_s

def compute_combined_torques(cyl1_instant_torque):
    m_s_3 = np.roll(cyl1_instant_torque, 1800)
    m_s_4 = np.roll(cyl1_instant_torque, 3600)
    m_s_2 = np.roll(cyl1_instant_torque, 5400)
    return cyl1_instant_torque + m_s_3 + m_s_4 + m_s_2 
    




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

def plot_harmonics_stem(fourier_amplitudes, number_of_harmonics):
    fig, ax = plt.subplots(figsize=(6, 5))
    plt.stem(np.arange(number_of_harmonics+1), fourier_amplitudes[:(number_of_harmonics+1)])
    ax.set_xlabel(r"Harmonic index $k$")
    ax.set_ylabel("Pressure amplitude [bar]")
    # ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_real_vs_fourier(crank_angles, real_pressures, fourier_approx_pressures):
    plt.plot(crank_angles+360, real_pressures, label="Filtered pressure")
    plt.plot(crank_angles+360, fourier_approx_pressures, "--", label=f"First 20 harmonics")
    plt.xlabel("Crank angle [°]")
    plt.ylabel("Pressure [bar]")
    plt.grid(True)
    plt.legend()
    plt.show()

def plot_multicyl_torques(crank_angles, cyl1_torque):
    m_s_1 = cyl1_torque
    m_s_3 = np.roll(m_s_1, 1800)
    m_s_4 = np.roll(m_s_1, 3600)
    m_s_2 = np.roll(m_s_1, 5400)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(crank_angles, m_s_1, "", label=r"1")
    ax.plot(crank_angles, m_s_3, "", label=r"3")
    ax.plot(crank_angles, m_s_4, "", label=r"4")
    ax.plot(crank_angles, m_s_2, "", label=r"2")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_combined_torques(crank_angles, combined_torque):

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(crank_angles, combined_torque, "", label="combined torque")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plt.show()

def plot_rotating_vector(instant_torque):
    k = 1  # Engine order 0.5
    N = len(instant_torque)
    fig, ax = plt.subplots()

    for cylinder, shift in [(1, 0), (3, 1800), (4, 3600), (2, 5400)]:
        torque = np.roll(instant_torque, shift)
        z = (2 / N) * compute_FFT(torque)[k]

        ax.plot([0, z.real], [0, z.imag], color="red")
        ax.annotate(str(cylinder), (z.real, z.imag),
                    xytext=(4, 4), textcoords="offset points")

    radius = abs(z)  # All four shifted copies have the same harmonic amplitude
    ax.add_patch(plt.Circle((0, 0), radius, fill=False, color="black"))
    ax.set_aspect("equal")
    ax.set_title(f"Engine order = {k / 2:g}")
    ax.grid(True, alpha=0.3)
    plt.show()



fft_coeffs_raw = compute_FFT(pressure_data)
scaled_fft_coeffs = scale_FFT_coeffs(fft_coeffs_raw)
approximated_pressures = fourier_approx(fft_coeffs_raw, 20, pressure_data)

instant_torque = compute_instant_torque(cyl1, pressure_data, 2000)
torque_fft_coeffs_raw = compute_FFT(instant_torque)
torque_scaled_fft_coeffs = scale_FFT_coeffs(torque_fft_coeffs_raw)
approximated_torques = fourier_approx(torque_fft_coeffs_raw, 20, instant_torque)

combined_instant_torque = compute_combined_torques(instant_torque)
combined_torque_fft_coeffs_raw = compute_FFT(combined_instant_torque)
combined_torque_scaled_fft_coeffs = scale_FFT_coeffs(combined_torque_fft_coeffs_raw)
approximated_combined_torque = fourier_approx(combined_torque_fft_coeffs_raw, 20, instant_torque)


# plot_harmonics_stem(scaled_fft_coeffs, 20)
# plot_real_vs_fourier(cyl1["axis"], pressure_data, approximated_pressures)

# plot_generic(cyl1["axis"]+360, instant_torque, False)
# plot_harmonics_stem(torque_scaled_fft_coeffs, 20)
# plot_real_vs_fourier(cyl1["axis"], instant_torque, approximated_torques)

# plot_multicyl_torques(cyl1["axis"]+360, instant_torque)
# plot_combined_torques(cyl1["axis"]+360, combined_instant_torque)
# plot_harmonics_stem(combined_torque_scaled_fft_coeffs, 20)
# plot_real_vs_fourier(cyl1["axis"], combined_instant_torque, approximated_combined_torque)
# plot_rotating_vector(instant_torque)