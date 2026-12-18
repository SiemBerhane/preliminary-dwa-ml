from matplotlib import pyplot as plt
import numpy as np

def plot_scans(ax, freq, ampl, wire_id, res_freq=None, title=None, label=None, colour='blue'):
    """"
    """
    valid = np.array(freq) > 0 # this is not working on raw data
    ax.plot(np.array(freq)[valid], np.array(ampl)[valid], color=colour, linewidth=1.5, marker='.', markersize=2, label=label)

    if res_freq is not None:
        ax.axvline(x=res_freq, color='red', linestyle='--', label=f'Resonant Frequency: {res_freq:.2f} Hz')
        

    if title is not None:
        ax.set_title(title, fontsize=16)

    # if xlabel is not None:
    #     ax.set_xlabel(xlabel, fontsize=14)

    # if ylabel is not None:
    #     ax.set_ylabel(ylabel, fontsize=14)
    ax.legend()
    ax.grid(True)

    return ax

# function for plotting specific wire given uid
# functino for plotting random model output
# function for plotting specific wire model output
