from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import librosa.display
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .audio import feature
from . import CLASSES
from .util import write

def eda(cfg,df):
    out=Path(cfg['drive_root'])/'reports/eda';out.mkdir(parents=True,exist_ok=True);valid=df[df.exclusion_reason.isna()]
    table=valid.groupby(['corpus','split','canonical_label']).size().rename('count').reset_index();table.to_csv(out/'counts.csv',index=False)
    table.pivot_table(index=['corpus','canonical_label'],columns='split',values='count',fill_value=0).plot.bar(stacked=True,figsize=(14,6))
    plt.ylabel('Utterances');plt.title('English core counts by corpus, class and speaker partition');plt.tight_layout();plt.savefig(out/'counts.png');plt.close()
    valid.groupby(['corpus','split']).speaker_id.nunique().to_csv(out/'speakers.csv')
    valid[['sample_id','corpus','canonical_label','duration_s']].to_csv(out/'durations.csv',index=False)
    fig,ax=plt.subplots()
    for corpus,g in valid.groupby('corpus'):ax.hist(g.duration_s,bins=35,alpha=.5,label=corpus)
    ax.set(xlabel='Seconds',ylabel='Utterances',title='Decoded duration distribution');ax.legend();fig.tight_layout();fig.savefig(out/'durations.png');plt.close(fig)
    for label in CLASSES:
        row=valid[(valid.canonical_label==label)&(valid.split=='train')].iloc[0]
        y,sr=sf.read(Path(cfg['local_cache_root'])/'waveforms'/(row.sample_id.replace(':','_')+'.wav'),dtype='float32')
        fig,axes=plt.subplots(7,1,figsize=(12,18));t=np.arange(len(y))/sr
        axes[0].plot(t,y);axes[0].set(ylabel='Amplitude',title=row.sample_id+' | train | '+label)
        stft=librosa.amplitude_to_db(np.abs(librosa.stft(y,n_fft=512,hop_length=160,win_length=400)),ref=np.max)
        librosa.display.specshow(stft,sr=sr,hop_length=160,x_axis='time',y_axis='hz',ax=axes[1]);axes[1].set_title('STFT magnitude dB')
        mel=feature(y,'cnn');mfcc=feature(y,'bilstm')
        librosa.display.specshow(mel,sr=sr,hop_length=160,x_axis='time',ax=axes[2]);axes[2].set(ylabel='Mel band',title='Log-Mel 128')
        librosa.display.specshow(mfcc,sr=sr,hop_length=160,x_axis='time',ax=axes[3]);axes[3].set(ylabel='Coefficient',title='MFCC 40')
        f0,voiced,_=librosa.pyin(y,fmin=50,fmax=500,sr=sr,frame_length=1024,hop_length=160)
        axes[4].plot(librosa.times_like(f0,sr=sr,hop_length=160),np.where(voiced,f0,np.nan));axes[4].set(ylabel='Hz',title='Pitch (unvoiced NaN)')
        rms=librosa.feature.rms(y=y,frame_length=512,hop_length=160)[0];zcr=librosa.feature.zero_crossing_rate(y,frame_length=512,hop_length=160)[0]
        axes[5].plot(librosa.times_like(rms,sr=sr,hop_length=160),rms);axes[5].set_ylabel('RMS')
        axes[6].plot(librosa.times_like(zcr,sr=sr,hop_length=160),zcr);axes[6].set(xlabel='Seconds',ylabel='ZCR')
        fig.tight_layout();fig.savefig(out/(label+'_processing.png'));plt.close(fig)
        np.savez_compressed(out/(label+'_processing.npz'),waveform=y,stft_db=stft,mel=mel,mfcc=mfcc,f0=f0,voiced=voiced,rms=rms,zcr=zcr)
    write(out/'feature_config.json',{'sample_rate':16000,'n_fft':512,'win_length':400,'hop_length':160,'mel_bands':128,'mfcc':40,'pitch_hz':[50,500]})
