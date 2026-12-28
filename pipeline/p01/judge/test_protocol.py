"""Regression tests. Run from the root with python judge/test_protocol.py."""
from metrics import *
from check3d import N, rates

def run():
    # The camera looks toward positive Z. The silhouette must not change with scale.
    cam=np.array([50.,50.,40.,0.,100.,80.])
    vertices=np.array([[-.4,-.2,2],[.4,-.2,2],[.4,.2,2],[-.4,.2,2]])
    faces=np.array([[0,1,2],[0,2,3]])
    mask=silhouette(vertices,faces,cam)
    assert mask.sum()==200 and mask[35:45,40:60].all()
    assert silhouette(vertices*[1,1,-1],faces,cam).sum()==0
    assert np.array_equal(mask,silhouette(vertices*15,faces,cam))
    cam[3]=-.057
    mask=silhouette(vertices*[1.8,1.8,1.],faces,cam)
    y,x=np.mgrid[:80,:100]
    q=cv2.undistortPoints(np.c_[x.ravel()+.5,y.ravel()+.5],np.array([[50.,0,50.],[0,50.,40.],[0,0,1.]]),np.array([-.057,0,0,0]))
    assert np.array_equal(mask,np.all(abs(q)<[.36,.18],axis=-1).reshape(80,100))
    # Clockwise transform convention. Also check the other initialization at pi.
    a=np.random.default_rng(291).normal(size=(8000,3))
    for yaw in [.012,-.02,np.pi-.017,-np.pi+.012]:
        t=np.array([yaw,.014,-.03,.021])
        target=a@rot(t[0]).T+t[1:]
        fitted=align(a,target,3.)
        np.testing.assert_allclose(a@rot(fitted[0]).T+fitted[1:],target,atol=1.e-6)
    assert rates(np.zeros(N),np.zeros(N),19)['f1_10cm']==1
    assert rates(np.ones(N),np.ones(N),19)['f1']==0
    assert rates(np.full(N,.12),np.full(N,.12),19)['f1']==1
    assert rates(np.full(N,.12),np.full(N,.12),19)['f1_10cm']==0
    # Median of paired differences can differ from the difference of medians.
    r=lambda v:{i:{k:q for k in ('iou','eroded','dilated')} for i,q in enumerate(v)}
    result=paired(r([.4,.5,.6]),r([.61,.52,.55]))['iou']
    assert abs(result['median_pp']-2)<1.e-8
    assert result['positive']==2 and result['negative']==1
    print('Projection, registration, paired IoU, threshold tests passed.')
if __name__=='__main__':run()
