import os 
import gc
import glob
import tqdm
import logging
import pandas as pd
import numpy as np
import torch 
from torch.utils.data import Dataset, DataLoader, ConcatDataset


TOPOLOGY_MAP = {
    "h2h" : 0.0,
    "m2m" : 0.2,
    "h2m" : 0.3, 
    "m2h" : 0.5,  
    "rtt_h2m" : 0.4, 
    "rtt_m2h" : 0.6, 
}

FREQUENCY_MAP = {
    "5.0Hz": 5, 
    "10.0Hz": 10,
    "20.0Hz": 20, 
    "50.0Hz": 50, 
    "100.0Hz": 100,
    "200.0Hz": 200, 
}

QOS = {
    "best_effort":0.0, 
    "reliable":1.0,
}


# -------- Horizons (model's output) ------------------
HORIZONS = [1, 5, 10, 20]
HORIZON_MAX = max(HORIZONS)


# -------- Quantiles (also model's output) --------------------------------
QUANTILES = [0.05, 0.50, 0.95]




# --------- Configuration ---------------------------
WINDOW_SIZE = 50                       # analyzed window (W)



# ---------- Message-observable variables (raw signal) ---------------------------
DATA_FOLDER = "../../data/raw"          # folder with the raw data 
REQUIRED_DATA = ["seq", "tx", "rx"]     # csv structure for train the network
FREQ_MAX = max(FREQUENCY_MAP.values())     # max analyzed frequency 



logger = logging.getLogger("[DATA PIPELINE]")
logging.basicConfig(level=logging.DEBUG)


def metadata_from_filename(filename): 
    """
    Extracts QoS, topology, and frequency from the filename

    Argument: 
        - filename: file's path 

    Returns: 
        - tuple: (topology, qos, freq_hz)
    """

    basename = os.path.basename(filename).replace(".csv", "")
    parts = basename.split("_")


    measure_type = parts[0]      # latency (one-way-path) / rtt /(round time trip)
    scenario = parts[1]


    try: 

        # ------------------- identify topology ------------------------
        if measure_type == "rtt": 
            topology_key = f"rtt_{scenario}"
        elif measure_type == "latency": 
            topology_key = scenario
        else: 
            raise ValueError(f"Unknown measure_type '{measure_type}' in  {basename}")



        # -------------------- identify qos and frequency --------------------
        if parts[2] == "best" and parts[3] == "effort": 
            qos_policy = "best_effort"
            frequency = parts[4]


        elif parts[2] == "reliable": 
            qos_policy = parts[2]
            frequency = parts[3]
        
        else: 
            raise ValueError(f"Unknown qos policy {parts[2]} in {basename}")



        # -------------- get value from the dictionary ---------------------
        qos = float(QOS.get(qos_policy))
        freq_hz = float(FREQUENCY_MAP.get(frequency))
        topology = float(TOPOLOGY_MAP.get(topology_key))


        # ---------- debug -------------
        logger.debug(f" File {basename} is: Qos: {qos} | Freq: {freq_hz} | Topology: {topology}\n")



        return qos, freq_hz, topology

    
    except Exception as e: 
        
        logging.error(f"Error parsing metadata from {filename}: {e}")
        raise 




def load_raw_data(filepath):

    """
    Returns raw data from a given CSV file

    Arguments: 
        - filepath: filepath for a given CSV 
    
    Returns: 
        - seq_raw: Message seq ID
        - tx_raw: ROS 2 timestamp from when the transmission happened  
        - rx_raw: ROS 2 timestamp from when the reception happened 

    """

    try:

        # optimize memory
        df = pd.read_csv(filepath, usecols=lambda c: c in REQUIRED_DATA)

        # ---------- verify if the csv data is valid  ---------
        
        for col in REQUIRED_DATA: 
            if col not in df.columns: 
                raise ValueError(f"Missing column '{col}' in {filepath}! Available: {df.columns.tolist()}")
            

        # ------------ extract data from the csv --------------

        msg_seq_raw = pd.to_numeric(df[REQUIRED_DATA[0]], errors="coerce")
        msg_tx_raw = pd.to_numeric(df[REQUIRED_DATA[1]], errors="coerce")
        msg_rx_raw = pd.to_numeric(df[REQUIRED_DATA[2]], errors="coerce")

        return msg_seq_raw, msg_tx_raw, msg_rx_raw


    
    except Exception as e: 
        logger.error(f"Error loading {filepath}: {e}")
        raise



def compute_features(msg_seq, msg_rx, msg_tx, qos, topology, freq):
    """
    Computes the 6 input features for training the TCN as a float32 NumPy array.

    Arguments:
        - msg_seq: raw data of the messages seq id
        - msg_rx: raw data of the message reception time
        - msg_tx: raw data of the message transmission time
        - qos: id for the selected qos policy
        - topology: id for the selected topology
        - freq: raw value of the selected frequency

    Returns:
        - features: np.ndarray of shape (N, 6) with dtype float32
    """



    try:
        seq_arr = msg_seq.to_numpy(dtype=np.float64)
        tx_arr = msg_tx.to_numpy(dtype=np.float64)
        rx_arr = msg_rx.to_numpy(dtype=np.float64)



        # -- latency (ns -> ms)
        l_t_ms = (rx_arr - tx_arr) / 1e6



        # -- inter-arrival time a(t) (ns -> ms)
        a_t_ms = np.empty_like(rx_arr)
        a_t_ms[0] = 0.0
        a_t_ms[1:] = (rx_arr[1:] - rx_arr[:-1]) / 1e6



        # -- vectorized sequence delta (packet loss / out-of-order detection)
        running_max = np.maximum.accumulate(seq_arr)
        prev_max = np.roll(running_max, 1)
        prev_max[0] = -1.0



        delta_sigma = np.where(
            seq_arr > prev_max,
            seq_arr - prev_max - 1.0,
            1.0
        )
        delta_sigma[0] = 0.0



        # -- metadata columns
        n_rows = len(seq_arr)
        freq_norm = np.full(n_rows, freq / FREQ_MAX, dtype=np.float32)
        q_col = np.full(n_rows, qos, dtype=np.float32)
        c_col = np.full(n_rows, topology, dtype=np.float32)



        # -- stack directly into a contiguous float32 matrix of shape (N, 6)
        features = np.column_stack([
            l_t_ms.astype(np.float32),
            a_t_ms.astype(np.float32),
            delta_sigma.astype(np.float32),
            freq_norm,
            q_col,
            c_col,
        ])



        if np.isnan(features).any():
            logger.warning("Feature matrix contains NaN values!")



        return features



    except Exception as e:
        logger.error(f"Error computing features: {e}")
        raise







class MultiHorizonDataset(Dataset):

    def __init__(self, features_array, window_size=WINDOW_SIZE, horizons=HORIZONS, max_horizon=HORIZON_MAX):
        """
        Creates a Pytorch Dataset that pairs sliding windows of feature (X) with their corresponding future latency targets (Y) across multiple horizons 

        Arguments: 
            - X_windows: matrix of sliding windows (N_samples, window_size, n_features)
            - latency_series: 1D array containing the raw latency values 
            - horizons: list of step-ahead forecast horizons 
            - max_horizons: maximum value in horizons, used to discard windows that don't have a valid future target 


        Returns:
            - X: tensor of shape (N_samples, window_size, n_features)
            - Y: tensor of shape (N_samples, len(horizons)) representing the true latency at t+h for each horizon h

        """

        self.horizons = horizons
        self.max_horizon = max_horizon
        self.window_size = window_size


        # -------- store the 2D sequence once in float32
        self.data = torch.as_tensor(features_array, dtype=torch.float32)
        self.latency = self.data[:, 0]


        # -------- number of valid sliding windows that have targets up to max_horizon
        self.num_samples = max(0, len(self.data) - self.window_size - self.max_horizon + 1)



    def __len__(self):
        """
        Returns the total number of valid samples (sliding windows) in the dataset 
    
        Returns: 
            - int: number of samples available (size of the X tensor)
        """
        return self.num_samples




    def __getitem__(self, index):
        """
        Retrieves a single sample and its corresponding target at the given index

        Arguments: 
            - index: index of the sample to retrieve

        Returns: 
            - tuple: (X_sample, Y_target) where:
                - X_sample: tensor of shape (window_size, 6) with the historical features
                - Y_target: tensor of shape (len(horizons),) with the future latency values
        """


        window_end = index + self.window_size
        x_sample = self.data[index:window_end]



        last_idx = window_end - 1 
        y_target = torch.stack([self.latency[last_idx + h] for h in self.horizons])



        return x_sample, y_target




def load_single_file_dataset(filepath): 

    """
    Helper function so all intermediate Pandas/NumPy buffers go out of scope
    and are freed immediately after each file is processed.
    """

    qos, freq_hz, topology = metadata_from_filename(filename=filepath)
    msg_seq_raw, msg_tx_raw, msg_rx_raw = load_raw_data(filepath=filepath)
    features = compute_features(
        msg_seq=msg_seq_raw, 
        msg_rx= msg_rx_raw, 
        msg_tx= msg_tx_raw, 
        qos= qos, 
        topology= topology, 
        freq= freq_hz
    )

    return MultiHorizonDataset(features_array=features)





def build_dataloader(folder_path, batch_size = 64, shuffle = True, num_workers = 0):

    """
    Loads all CSVs files from a directory, proccess telemetry features into sliding windows and returns 
    a PyTorch DataLoader 

    Argument: 
        - folder_path: Path to the directory containig the CSV files 
        - batch_size: Number of samples per batch to load
        - shuffle: Whether to reshuffle the data at every epoch 

    Returns: 
        - DataLoader: PyTorch DataLoader containing the concatenated multi-horizon datasets
    """ 

    # Find all CSV files in the target directory
    all_files = sorted(glob.glob(os.path.join(folder_path, "*.csv")))


    if not all_files: 
        raise ValueError(f"Could not find CSV files in {folder_path}!")
    logger.info(f"Found {len(all_files)} files in {folder_path}")


    datasets = []

    # iterates over each csv file with a progress bar
    for filepath in tqdm.tqdm(all_files, desc=f"Loading {os.path.basename(folder_path)}"): 

        try: 
            dataset = load_single_file_dataset(filepath)

            if len(dataset) > 0: 
                datasets.append(dataset)

            else: 
                logger.warning(f"Skipping {filepath}: not enough rows for window + horizon.")

        except Exception as e: 

            # log file-level error without the rest of the pipeline
            logger.error(f"Error processing {filepath}: {e}")


    # combine all per-file dataset into a unified one
    full_dataset = ConcatDataset(datasets=datasets)
    logger.info(f"Total samples in {folder_path}: {len(full_dataset)}")


    # return the complete dataset
    return DataLoader(
        full_dataset, 
        batch_size=batch_size, 
        shuffle=shuffle, 
        num_workers=num_workers, 
        pin_memory=torch.cuda.is_available(),
    )



