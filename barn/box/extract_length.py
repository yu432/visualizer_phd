"""Single-number interface to the reference. Do not export positions, widths, heights, angles, vertices or poses."""
import sys,numpy as np, cv2
from plyfile import PlyData
from scipy import ndimage
def longest(filename):
    cloud=PlyData.read(filename)['vertex'].data
    # Vertical axis is Z in the supplied scan. Remove ground using a modal height from the bottom third.
    Z=cloud['z']
    hist,edges=np.histogram(Z[Z<=np.quantile(Z,.33)],bins=np.arange(np.floor(Z.min()),np.ceil(Z.max())+.05,.05))
    ground=edges[hist.argmax()]+.025
    # Dominant above-ground footprint, connected in a 10 cm raster. Discard isolated scan returns.
    mask=Z>ground+.5
    xy=np.stack([cloud[name][mask] for name in ('x','y')],axis=1).astype('f')
    cell=np.floor(xy*10).astype(np.int32);cell-=cell.min(0)
    shape=cell.max(0)+1
    ids=cell[:,0]*shape[1]+cell[:,1]
    count=np.bincount(ids,minlength=int(np.prod(shape))).reshape(shape)
    labels,_=ndimage.label(count>=8,structure=np.ones((3,3)))
    winner=1+np.argmax(np.bincount(labels.ravel())[1:])
    use=labels.ravel()[ids]==winner
    # Gravity-aligned minimum-area box, using only the largest connected building component.
    a,b=cv2.minAreaRect(cv2.convexHull(xy[use]))[1]
    return float(max(a,b,np.ptp(Z[mask][use])))
if __name__=='__main__':print(f'{longest(sys.argv[1]):.6f}')
