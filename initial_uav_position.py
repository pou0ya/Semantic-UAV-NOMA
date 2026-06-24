import numpy as np

def initial_uav_position(L, I, h):
    """Initialize UAV positions equally spaced along the road length
    
    Args:
        L (float): Length of the road
        I (int): Number of UAVs
        h (float): Altitude of UAVs
    
    Returns:
        tuple: (X_UAV, Y_UAV) arrays containing x and y coordinates of UAVs
    """
    # Calculate positions
    LL = L - 2 * L / I
    A = LL / (I - 1)
    a = 1
    X_UAV = np.zeros(I)
    
    for i in range(I):
        if i == 0:  # First UAV (Python uses 0-based indexing)
            X_UAV[i] = L / I
        elif i == I - 1:  # Last UAV
            X_UAV[i] = L - L / I
        else:  # Middle UAVs
            X_UAV[i] = L / I + a * A
            a += 1
    
    # All UAVs have same Y coordinate
    Y_UAV = 500 * np.ones(I)
    
    # Optional plotting (uncomment if needed)
    # fig = plt.figure()
    # ax = fig.add_subplot(111, projection='3d')
    # ax.scatter(X_UAV, Y_UAV, h*np.ones(I), c='b', marker='*')
    # plt.show()
    
    return X_UAV, Y_UAV