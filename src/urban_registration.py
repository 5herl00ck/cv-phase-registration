"""Directional methods for this pair of opposing views, calibrated in image pixels."""
import cv2 as cv
import numpy as np
from adaptive import baseline, grid
from refine import register_refined

METHODS = ['raw','phase','SIFT','ORB','ECC','adaptive','SGBM','directional']
# Rounded direction from the two view azimuths. Positive y points down.
AXIS = np.float32([.5, np.sqrt(.75)])


def stereo(a,b,sign):
    # Rotate to approximately horizontal disparity, with space for the corners.
    h = cv.getRotationMatrix2D((255.5,255.5), 60 if sign==1 else 240, 1)
    h[:,2] += 128
    p,q = (cv.warpAffine(im,h,(768,768),borderMode=cv.BORDER_REFLECT_101) for im in (a,b))
    model = cv.StereoSGBM_create(minDisparity=-16,numDisparities=96,blockSize=7,
                    P1=8*49,P2=32*49,disp12MaxDiff=1,preFilterCap=31,
                    uniquenessRatio=5,mode=cv.STEREO_SGBM_MODE_SGBM_3WAY)
    d = model.compute(p,q).astype('f')/16
    d[d < -16] = 0
    return cv.warpAffine(d,cv.invertAffineTransform(h),(512,512),flags=cv.INTER_NEAREST)


def features(im):
    x = cv.GaussianBlur(im.astype('f'),(5,5),.95)
    high = x-cv.blur(x,(13,13))
    dx = cv.Sobel(x,cv.CV_32F,1,0,scale=.125)
    dy = cv.Sobel(x,cv.CV_32F,0,1,scale=.125)
    amp = cv.magnitude(dx,dy)+6
    return cv.merge((high/(np.abs(high)+12),dx/amp,dy/amp))


def directional(a,b,sign):
    # Pixelwise comparison in a narrow family of height-dependent translations.
    x = features(a)
    pad = 84
    y = cv.copyMakeBorder(features(b),pad,pad,pad,pad,cv.BORDER_REFLECT_101)
    best = np.full(a.shape,np.inf,'f')
    field = np.zeros(a.shape,'f')
    for s in range(-16,80):
        u,v = pad-np.rint(sign*s*AXIS).astype(int)
        f,g,h = cv.split(cv.absdiff(x,y[v:v+512,u:u+512]))
        cost = .5*f+.25*(g+h)
        cost = .65*cv.blur(cost,(15,15))+.35*cv.blur(cost,(33,33)) + .0007*abs(s)
        better = cost<best
        field[better] = s
        np.minimum(best,cost,out=best)
    return cv.medianBlur(field,5)


def methods(a,b,sign=1):
    for name in METHODS:
        if name == 'adaptive':
            m,mode = register_refined(a,b)
        elif name in ('SGBM','directional'):
            d = (stereo if name=='SGBM' else directional)(a,b,sign)
            m = grid(512)-d[:,:,None]*(sign*AXIS)
            mode = 'dense'
        else:
            m,mode = baseline(a,b,name)
        yield name,m,mode
