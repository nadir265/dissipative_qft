import numpy as np
import matplotlib.pyplot as plt
import multiprocessing as mp
import pickle
import os
from tqdm.notebook import tqdm

def saver(object, filename):
    pickle.dump(object, open(filename, "wb"))


def loader(filename):
    object = pickle.load(open(filename, "rb"))

    return object


DATA_ID = "../../data"
FIGURE_ID = "../../latex/figures"


def image_path(fig_id):
    return os.path.join(FIGURE_ID, fig_id)


def data_path(data_id):
    return os.path.join(DATA_ID, data_id)
