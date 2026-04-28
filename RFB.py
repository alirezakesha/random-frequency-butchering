from scipy.signal import savgol_filter
from statsmodels.nonparametric.kernel_regression import KernelReg
from scipy.fft import fft, fftfreq,ifft
import random as rd
import numpy as np
import pandas as pd 
from numpy import random
from tqdm.notebook import tqdm

class FFT_filter:
    def __init__(self,threshold=5,filter_type='highpass',T=1/256,width=5):
        self.threshold = threshold
        self.filter_type = filter_type
        self.T = T
        self.N = 5120
        self.width = width
    def _filter(self,x):
        """
        threshold: cut off of the filter when the filter_type is set to highpass or 
                   lowpass. when filter_type is set to bandpass, threshold will be the 

        """
        N = x.shape[0] #5120
        yf = fft(x)
        xf = fftfreq(self.N,self.T)
    #     Fpositivie = np.where(xf>=0)[0]
        #
        freq_thr = self.threshold
        if self.filter_type == 'highpass':
            spectrum_filter = yf*(np.absolute(xf) > freq_thr)
        elif self.filter_type == 'lowpass': 
            spectrum_filter = yf*(np.absolute(xf) < freq_thr)
        elif self.filter_type == 'bandpass':
            start = freq_thr
            stop = freq_thr + self.width 
            spectrum_filter = yf*(np.logical_and((np.absolute(xf) > start),(np.absolute(xf) < stop)))
        signal_filter = ifft(spectrum_filter)
        #
        return signal_filter
    
    def filter(self,X):
        #
        result = np.zeros(X.shape).astype(np.float32)
        self.N = X.shape[1]
        #
        # does it have channal? 
        #
        channel_exist = False
        if len(X.shape) > 2:
            channel_exist = True
        ###########
        n_channel = X.shape[-1]

        if channel_exist: 
            for i in range (len(X)):
                for c in range (n_channel):
                    tmp= self._filter(X[i,:,c]).real
                    result[i,:,c] = tmp
        else:
            for i in range(len(X)):
                tmp = self._filter(X[i]).real
                result[i,:] = tmp

        return result
    def fft(self,x):
        tmp = self._filter(x)
        yf  = fft(tmp)
        xf  = fftfreq(self.N,self.T)
        #Fpositivie = np.where(xf>=0)[0]
        return yf[:self.N//2]
        
    def fft_plot(self,x):
        tmp = self._filter(x)
        yf  = fft(tmp)
        xf  = fftfreq(self.N,self.T)
        Fpositivie = np.where(xf>=0)[0]
        plt.plot(xf[:self.N//2],yf[:self.N//2].real)
        start = find_start(yf[:self.N//2].real)
        end = find_end(yf[:self.N//2].real,start)
        #plt.vlines(xf[:self.N//2],ymin = min(yf), 
        #           ymax = max(yf),[xf[:self.N//2][start],xf[:self.N//2][end]]
        #           )
        plt.axvline(xf[0],color='r')
        plt.axvline(xf[end],color='r')

        
def RandButch(x_train, x_test,filter_type=4 , n_channel = 20, verbose = True ):
    """
   
    Input: 
        X_train: 2D (float) array 
        X_test: 2D (float) array
        Filter_type: (int)
                     could be 1,2,3,4
                     1 belongs to low_pass
                     2 belongs to highpass
                     3 belongs to bandpass
                     4 belongs to mixed pass
                     
    Output: 
        return x_train_ff and x_test_ff in 3D 
    """
    width = [5,10,15,20,25] 
    filters_1 = ['lowpass']
    filters_2 = ['highpass']
    filters_3 = ['bandpass']
    filters_4 = ['lowpass','highpass','bandpass']
    filters = ['lowpass','highpass','bandpass']
    if filter_type == 1:
        filters = filters_1
    elif filter_type == 2:
        filters = filters_2
    elif filter_type == 3:
        filters = filters_3 
    else: 
        filters = filters_4
        

    ###################
    ###################
    x_train_ff = np.zeros((x_train.shape[0],x_train.shape[1],n_channel))
    x_test_ff = np.zeros((x_test.shape[0],x_test.shape[1],n_channel))
    with tqdm(total=n_channel,disable= not (verbose)) as pbar:        
        for i in range (n_channel):
            start = random.randint(0,128)
            w = rd.choice(width)
            f = rd.choice(filters)
            #print(i, end = '\t')
            #end = start + w 
            myFFT = FFT_filter(threshold=start,filter_type=f,width=w)
            x_train_tmp = myFFT.filter(x_train)
            x_test_tmp = myFFT.filter(x_test)
            x_train_ff[:,:,i] = x_train_tmp 
            x_test_ff[:,:,i] = x_test_tmp 
            pbar.update(1)
    x_train_ff = np.dstack((x_train_ff,x_train.reshape(-1,x_test.shape[1],1)))
    x_test_ff = np.dstack((x_test_ff,x_test.reshape(-1,x_test.shape[1],1)))
    return x_train_ff,x_test_ff



def RandButch_multichannel(x_train, x_test,filter_type=4 , n_channel = 20, verbose = True ):
    """
    X_train should be in format of (#sample, length, #channels)
    Input: 
        X_train: 2D (float) array 
        X_test: 2D (float) array
        Filter_type: (int)
                     could be 1,2,3,4
                     1 belongs to low_pass
                     2 belongs to highpass
                     3 belongs to bandpass
                     4 belongs to mixed pass
                     
    Output: 
        return x_train_ff and x_test_ff in 3D 
    """
    width = [5,10,15,20,25] 
    
    filters_1 = ['lowpass']
    filters_2 = ['highpass']
    filters_3 = ['bandpass']
    filters_4 = ['lowpass','highpass','bandpass']
    filters = ['lowpass','highpass','bandpass']
    innate_channel = x_train.shape[-1]
    if filter_type == 1:
        filters = filters_1
    elif filter_type == 2:
        filters = filters_2
    elif filter_type == 3:
        filters = filters_3 
    else: 
        filters = filters_4
        

    ###################
    ###################
    x_train_ff = np.zeros((x_train.shape[0],x_train.shape[1],n_channel*innate_channel))
    x_test_ff = np.zeros((x_test.shape[0],x_test.shape[1],n_channel*innate_channel))

    with tqdm(total=n_channel,disable= not (verbose)) as pbar:        
        for i in range (n_channel):
            start = random.randint(0,128)
            w = rd.choice(width)
            f = rd.choice(filters)
            #print(i, end = '\t')
            #end = start + w 
            myFFT = FFT_filter(threshold=start,filter_type=f,width=w)
            x_train_tmp = myFFT.filter(x_train)
            x_test_tmp = myFFT.filter(x_test)
            x_train_ff[:,:,i*innate_channel:i*innate_channel+innate_channel] = x_train_tmp 
            x_test_ff[:,:,i*innate_channel:i*innate_channel+innate_channel] = x_test_tmp 
            pbar.update(1)
    x_train_ff = np.dstack((x_train_ff,x_train))
    x_test_ff = np.dstack((x_test_ff,x_test))
    return x_train_ff,x_test_ff


