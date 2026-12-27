# Writes the capture scripts: ui.json (0-17 s, the app) and outro.json (17-22 s, avatar only).
import json, math, sys, os
H=os.path.dirname(os.path.abspath(__file__)); F=60
def ease(x): x=max(0,min(1,x)); return x*x*x*(x*(6*x-15)+10)
def key(ks,t):
    if t<=ks[0][0]: return ks[0][1]
    for (a,x),(b,y) in zip(ks,ks[1:]):
        if t<b: k=ease((t-a)/(b-a)); return [p+(q-p)*k for p,q in zip(x,y)] if isinstance(x,list) else x+(y-x)*k
    return ks[-1][1]
# head [yaw,pitch,roll]; positive yaw looks to the viewer's right
HEAD=[(0,[-6,7,0]),(.35,[-6,7,0]),(.75,[-9,-2,5]),(1.6,[-7,0,7]),(2.6,[4,0,-3]),(3.4,[8,-2,-5]),(4.3,[-14,2,2]),(5,[-10,0,0]),
 (5.5,[-22,0,-4]),(6,[-20,0,-4]),(6.5,[22,-2,5]),(7,[14,0,13]),(7.5,[0,0,12]),(7.85,[0,-7,0]),(8.4,[0,-6,0]),(9,[-8,2,-5]),
 (9.6,[8,-2,5]),(10.6,[-7,0,-5]),(11.6,[6,0,6]),(12.4,[8,3,-2]),(13,[4,2,0]),(13.4,[0,-4,8]),(14,[0,0,6]),(14.6,[-10,0,-5]),(15.6,[8,-2,5]),(17,[0,0,-4]),
 (17.4,[-14,0,6]),(18.4,[-10,-3,9]),(19.6,[-16,0,3]),(20.8,[-9,-2,10]),(22,[-13,0,6])]
SMILE=[(0,.2),(.5,.2),(.9,.8),(4.8,.6),(6.4,.4),(7,.9),(7.5,.8),(7.8,0),(8.4,.1),(8.9,.8),(13,.6),(13.4,1),(17,.8),(22,.9)]
JAW=[(0,0),(.55,0),(.7,.4),(.85,.08),(1,.35),(1.12,.1),(1.25,.4),(1.4,.12),(1.55,.3),(1.75,.12),(5.4,.08),(5.7,.4),(5.95,.1),(6.2,.35),(6.5,.1),(7.6,.1),(7.8,.95),(8.35,.9),(8.7,.15),(13,.1),(13.3,.55),(13.9,.15),(14.8,.1),(15,.4),(15.2,.1),(15.5,.45),(15.8,.12),(17.3,.15),(17.6,.5),(18,.2),(22,.25)]
BROW=[(0,.1),(.7,.5),(2,.2),(7.6,.1),(7.8,1),(8.4,.9),(8.8,.2),(13,.2),(13.3,.7),(14,.3),(22,.35)]
BLINK=[2.75,4.35,6.22,9.3,10.8,12.3,14.35,16.1,18.7,20.6]
def shapes(t):
    b=max([0]+[1-abs(t-c)/.09 for c in BLINK]); 
    if t<.75: b=max(b,1-ease((t-.35)/.3))
    wink=ease((t-6.95)/.12)*(1-ease((t-7.4)/.14))
    talk=lambda x:max(0,min(1,x))
    return {"jawOpen":talk(key(JAW,t)),"mouthSmileLeft":key(SMILE,t),"mouthSmileRight":key(SMILE,t)*.95,"browInnerUp":key(BROW,t),"eyeBlinkLeft":talk(max(b,wink)),"eyeBlinkRight":talk(b)}
# cursor in window points; press = click
CUR=[(0,[700,640]),(3.6,[640,640]),(4.6,[48,250]),(5.1,[42,245]),(5.7,[330,560]),(8.2,[330,560]),(8.8,[42,178]),(9.1,[42,178]),
 (9.45,[232,254]),(9.55,[232,254]),(9.95,[390,254]),(10.05,[390,254]),(10.45,[232,398]),(10.55,[232,398]),(10.95,[156,398]),(11.05,[156,398]),(11.45,[311,254]),(11.6,[311,254]),(12.7,[1096,None]),(14.2,[1096,None])]
def main(GO):
    cur=[(a,[x,GO if y is None else y]) for a,(x,y) in CUR]
    clicks=[5,9,9.5,10,10.5,11,11.5]
    fr=[]
    for i in range(17*F):
        t=i/F; d={"head":[round(v,3) for v in key(HEAD,t)],"shapes":{k:round(v,4) for k,v in shapes(t).items()},"pointer":[round(v,2) for v in key(cur,t)]}
        d["framing"]=[round(v,4) for v in key([(0,[5.3,.055,.385]),(1.2,[5.0,.058,.385]),(2,[4.9,.058,.384]),(3.3,[2.9,0,.325])],t)]
        if i==0: d.update(tab="avatar",tracking=True,backdrop="Midnight",panel=True)
        if t>3.3: del d["framing"]
        if any(i==round(c*F)-4 for c in clicks): d["down"]=True
        if any(i==round(c*F) for c in clicks): d["down"]=False
        if i==round(13*F): d["live"]=True
        fr.append(d)
    json.dump({"size":[1200,600],"scale":3,"fps":F,"theme":"dark","frames":fr},open(H+"/ui.json","w"))
    json.dump({"cur":cur,"clicks":clicks+[13]},open(H+"/cursor.json","w"))
    fr=[]
    for i in range(5*F+30):
        t=17-.5+i/F; d={"head":key(HEAD,t),"shapes":shapes(t)}
        if i==0: d.update(tracking=True,framing=[3.1,-.115,.335],pose=0)
        if i<30: d["save"]=False
        fr.append(d)
    json.dump({"size":[960,540],"scale":3,"fps":F,"theme":"dark","mode":"avatar","frames":fr},open(H+"/outro.json","w"))
main(float(sys.argv[1]) if len(sys.argv)>1 else 535)
