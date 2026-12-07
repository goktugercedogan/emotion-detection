import pandas as pd
from analysis.final_report_qa import gui_gate

def test_gui_gate_keeps_short_speech_in_full_benchmark_but_abstains():
    frame=pd.DataFrame({'speech_s':[.5,1.5,.5,1.5],'accepted':[True,True,False,False],'predicted_label':['neutral','happy','sad','angry']})
    confidence,eligible,accepted,states=gui_gate(frame)
    assert confidence.tolist()==[True,True,False,False]
    assert eligible.tolist()==[False,True,False,True]
    assert accepted.tolist()==[False,True,False,False]
    assert states.tolist()==['Insufficient speech','happy','Insufficient speech','Uncertain']
    assert len(frame)==4
