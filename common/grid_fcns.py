import numpy as np


def gridGenerator(nMesh, maxSize, minMaxSizeRatio):
    gridBoundary = np.zeros(nMesh)  # initialization of grid boundary vector

    A = np.array([[nMesh, np.sum(np.arange(nMesh))], [minMaxSizeRatio - 1, -(nMesh - 1)]])
    B = np.array([[maxSize], [0]])
    s = np.linalg.solve(A, B)
    h = s[0]
    dH = s[1]

    gridBoundary[0] = 0

    for i in range(1, nMesh):
        gridBoundary[i] = gridBoundary[i - 1] + h + (i - 1) * dH

    channelWidth = np.diff(gridBoundary)
    channelMeanSizes = gridBoundary[1:] - channelWidth / 2

    return gridBoundary, channelWidth, channelMeanSizes
