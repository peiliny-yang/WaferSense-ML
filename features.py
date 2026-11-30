import numpy as np


def calculate_defect_rate(wafer):
    # Calculate total dies
    total_dies = np.count_nonzero(wafer)
    failed_dies = np.count_nonzero(wafer == 2)
    # Calculate failed dies
    if total_dies == 0:
        return 0.0
    else:

        defect_rate = failed_dies / total_dies * 100
        # Return defect rate as a percentage
        return defect_rate


def get_defect_coordinates(wafer):
    # Find the coordinates of all failed dies
    position = np.argwhere(wafer == 2)
    # Return the coordinates
    return position


def get_wafer_center(wafer):
    # Get the number of rows and columns
    rows, cols = wafer.shape
    # Calculate the center row and column
    center = ((rows - 1) / 2, (cols - 1) / 2)
    # Return the center as a tuple
    return (center)


def calculate_mean_defect_distance(wafer):
    coordinates = get_defect_coordinates(wafer)
    r_c, c_c = get_wafer_center(wafer)

    # Check if there are no defects
    if len(coordinates) == 0:
        return 0.0

    # Create an empty list for distances
    distances = []
    # Loop through each defect coordinate
    for x, y in coordinates:
        distance = ((x - r_c) ** 2 + (y - c_c) ** 2) ** (1 / 2)
        # Calculate distance and append it to the list
        distances.append(distance)
    # Return the average distance
    return sum(distances) / len(distances)


def calculate_wafer_radius(wafer):
    coordinates = np.argwhere(wafer != 0)
    r_c, c_c = get_wafer_center(wafer)

    # Check if there are no valid dies
    if len(coordinates) == 0:
        return 0.0
    # Create an empty list for distances
    distances = []
    # Loop through each valid die
    for x, y in coordinates:
        distance = ((x - r_c) ** 2 + (y - c_c) ** 2) ** (1 / 2)
        # Calculate distance and append it to the list
        distances.append(distance)
    # Return the maximum distance
    return max(distances)


def calculate_normalized_distance(wafer):
    # Calculate the mean defect distance
    mean = calculate_mean_defect_distance(wafer)
    # Calculate the wafer radius
    radius = calculate_wafer_radius(wafer)
    # Prevent division by zero
    if radius == 0:
        return 0.0
        # Return the normalized distance
    normal_dis = mean / radius
    return normal_dis


def calculate_defect_distance_std(wafer):
    coordinates = get_defect_coordinates(wafer)
    r_c, c_c = get_wafer_center(wafer)
    radius = calculate_wafer_radius(wafer)

    # Check if there are no defects or radius is zero
    if radius == 0 or len(coordinates) == 0:
        return 0.0
    # Create an empty list for distances
    distances = []
    # Loop through each defect coordinate
    for x, y in coordinates:
        # Calculate the distance from the center
        distance = ((x - r_c) ** 2 + (y - c_c) ** 2) ** (1 / 2)
        # Normalize the distance and append it to the list
        distances.append(distance / radius)
    # Return the standard deviation
    return np.std(distances)


def calculate_defect_linearity(wafer):
    coordinates = get_defect_coordinates(wafer)

    # If there are fewer than 3 defects, return 0.0
    if len(coordinates) < 3:
        return 0.0
        # Calculate the covariance matrix
    cov_matrix = np.cov(coordinates, rowvar=False)
    # Calculate the eigenvalues
    eigenvalues = np.linalg.eigvalsh(cov_matrix)
    # Get the minimum and maximum eigenvalues
    max_value = max(eigenvalues)
    min_value = min(eigenvalues)
    # If the maximum eigenvalue is zero, return 0.0
    if max_value == 0:
        return 0.0
        # Return the linearity
    linearity = 1 - (min_value / max_value)
    return linearity


def extract_features(wafer):
    # Calculate defect rate
    defect_rate = calculate_defect_rate(wafer)
    # Calculate normalized mean defect distance
    normal_dis = calculate_normalized_distance(wafer)
    # Calculate the standard deviation
    stan_div = calculate_defect_distance_std(wafer)
    # Calculate defect linearity
    linearity = calculate_defect_linearity(wafer)
    # Store all four features in a dictionary
    dic = {
        "defect_rate": defect_rate,
        "normalized_distance": normal_dis,
        "standard_deviation": stan_div,
        "defect_linearity": linearity
    }
    # Return the dictionary
    return dic
