import json
import csv
from collections import defaultdict
import os
import pandas as pd
from api.models import  WiFiData
def read_json_file(file_path):
    with open(file_path, 'r') as file:
        return json.load(file)

def calculate_average_rssi(data):
    # Collect all rssi values for the same bssid at the same location using (bssid, x, y) as the key
    rssi_values = defaultdict(list)
    for entry in data:
        key = (entry['bssid'], entry['x'], entry['y'])
        rssi_values[key].append(entry['rssi'])
    # calculate average
    average_rssi = {key: sum(values)/len(values) for key, values in rssi_values.items()}
    return average_rssi

def generate_fingerprint_vector(unique_bssids, average_rssi):
    bssid_to_index = {bssid: index for index, bssid in enumerate(unique_bssids)}
    # prepare mappings of locations and corresponding fingerprint vectors
    fingerprint_vectors = defaultdict(lambda: [0] * len(unique_bssids))
    # fill vectors
    for key, rssi in average_rssi.items():
        bssid, x, y = key
        index = bssid_to_index[bssid]
        fingerprint_vectors[(x, y)][index] = rssi
    return fingerprint_vectors

def write_to_csv(fingerprint_vectors, unique_bssids):
    with open(os.getcwd()+'/dataset/wifi_fingerprint.csv', 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        # write the header
        writer.writerow(['x', 'y'] + unique_bssids)
       # Write the data for each row
        for position, vector in fingerprint_vectors.items():
            writer.writerow([position[0], position[1]] + vector)

def fingerprint_vectors_to_dataframe(fingerprint_vectors, unique_bssids):
    data_rows = []
    for position, rssi_vector in fingerprint_vectors.items():
        x, y = position
        row = [x, y] + rssi_vector
        data_rows.append(row)
    columns = ['x', 'y'] + unique_bssids
    df = pd.DataFrame(data_rows, columns=columns)
    
    return df

def main():
    data = get_fingerprint(0)
    average_rssi = calculate_average_rssi(data)
     # Get all unique BSSIDs and sort them
    all_unique_bssids = sorted(WiFiData.objects.values_list('bssid', flat=True).distinct())

    fingerprint_vectors = generate_fingerprint_vector(all_unique_bssids, average_rssi)
    write_to_csv(fingerprint_vectors, all_unique_bssids)
    print('A CSV file has been generated')

def get_fingerprint(data_type=0):
    ''' data type 0 = training, 1 = validation, 2 = test'''
    '''Get fingerprint data from the JSON file and return a DataFrame with the fingerprint vectors and unique BSSIDs'''
    if data_type not in [0,1,2]:
        raise ValueError('dataType should be 0 or 1 or 2')
    data = WiFiData.objects.filter(data_type=data_type).values('bssid', 'rssi', 'x', 'y')
    print('data_size', len(data))
    
    # Get all unique BSSIDs and sort them
    #all_unique_bssids = sorted(WiFiData.objects.values_list('bssid', flat=True).distinct())

    all_unique_bssids = sorted(set(
        (b or "").lower().strip()
        for b in WiFiData.objects.values_list('bssid', flat=True).distinct()
    ))
    average_rssi = calculate_average_rssi(data)
    fingerprint_vectors = generate_fingerprint_vector(all_unique_bssids, average_rssi)
    df = fingerprint_vectors_to_dataframe(fingerprint_vectors, all_unique_bssids)
    print('df shape',df.shape)
    print('all_unique_bssids length',len(all_unique_bssids))

    return df,all_unique_bssids

def create_prediction_vector(averaged_wifi_data, unique_bssids):
    '''Create a prediction vector from the averaged WiFi data and unique BSSIDs'''
    # Create a dictionary with BSSID as key and RSSI as value
    rssi_dict = {str(data['bssid']): data['rssi'] for data in averaged_wifi_data}

    # Extract the RSSI value from rssi_dict using the order unique_bssids and fill it with 0 if a certain BSSID doesn't exist
    rssi_values = [rssi_dict.get(str(bssid), 0) for bssid in unique_bssids]

    # Create a new DataFrame with the rssi_values
    X_pred = pd.DataFrame([rssi_values], columns=[str(bssid) for bssid in unique_bssids])
    print('----------------------', X_pred)

    return X_pred


if __name__ == '__main__':
    get_fingerprint()
    # main()