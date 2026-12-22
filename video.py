"""Render a silent, caption-led explainer with original graphics. Requires ffmpeg."""
from pathlib import Path
from functools import lru_cache
import subprocess

from PIL import Image, ImageDraw, ImageFont
from matplotlib import get_data_path
import pandas as pd
from report import DATA, NAMES

W,H,FPS = 1440,810,24
PAPER,INK,MUTE,WHITE = '#F7F5EF','#102D3C','#405E6A','#FFFFFF'
AQUA,GREEN,RED,PEACH,BLUE = '#9CE7CC','#006655','#AD432F','#FFCFB7','#DDE9EC'
FOLDER = Path(get_data_path())/'fonts/ttf'
@lru_cache(None)
def font(size,style):
    return ImageFont.truetype(str(FOLDER/f'DejaVu{style}.ttf'),size)

def write(x,y,s,size=31,color=INK,style='Sans',anchor='lm',maxw=None):
    f=font(size,style)
    if maxw:
        while d.textlength(s,font=f)>maxw:
            size-=1
            f=font(size,style)
        assert size>=20,s
    x1,y1,x2,y2=d.textbbox((x,y),s,anchor=anchor,font=f)
    assert 0<=x1<=x2<W and 0<=y1<=y2<H, (s,x1,y1,x2,y2)
    d.text((x,y),s,font=f,fill=color,anchor=anchor)

def bold(x,y,s,size=31,color=INK,**kw):
    write(x,y,s,size,color,'Sans-Bold',**kw)

def box(x1,y1,x2,y2,fill=WHITE,r=18):
    d.rounded_rectangle((x1,y1,x2,y2),radius=r,fill=fill)

def scene(i,section,title,subtitle,night=False):
    global im,d
    im=Image.new('RGB',(W,H),INK if night else PAPER)
    d=ImageDraw.Draw(im)
    bold(72,66,'NANOTABPFN   /   '+section.upper(),22,AQUA if night else GREEN)
    bold(1368,66,f'{i:02d}   /   12',22,AQUA if night else GREEN,anchor='rm')
    write(70,151,title,56,WHITE if night else INK,'Serif',maxw=1300)
    write(72,226,subtitle,30,BLUE if night else MUTE,maxw=1296)

def foot(text,night=False):
    write(72,738,text,28,AQUA if night else GREEN,'Sans-Bold',maxw=1290)

def frames():
    real=pd.read_csv('results/real.csv')
    r=real[real.condition=='main'].groupby(['dataset','arm']).mean(numeric_only=True)
    perm=pd.read_csv('results/placebo.csv').groupby(['dataset','arm']).mean(numeric_only=True)
    ratio=pd.read_csv('results/ratio.csv').query('support == 10').set_index('dataset')
    rev=pd.read_csv('results/adaptive.csv').query("condition=='main'").groupby('dataset').mean(numeric_only=True)
    # Each illustration uses hypothetical values, never participant records.
    scene(1,'The question','Can a tiny model learn economics?',
          'Train it on simulated choices. Then ask it to predict what people actually chose.',True)
    box(72,300,694,644,AQUA)
    box(722,300,1368,644,PEACH)
    bold(110,359,'01    /    SPENDING',23,GREEN)
    bold(760,359,'02    /    OPTING OUT',23,RED)
    for x,lines in [(110,['Which account gets','more of the budget?']),(760,['When will someone','reject both offers?'])]:
        for k,s in enumerate(lines):
            write(x,452+k*66,s,45,INK,'Serif',maxw=552)
    foot('Four real studies   /   2,904 participants   /   38,575 held-out decisions',True)
    yield 7,im

    scene(2,'Economic theory','Two ways to simulate a decision',
          'Each training table contains 50 examples of one problem. Only two prices enter the model.')
    box(72,292,702,660)
    box(728,292,1368,660)
    for x,t in [(106,'CES demand'),(762,'Quasilinear choice  /  QRUM')]:
        bold(x,342,t,32,GREEN,maxw=560)
    write(106,414,'One consumer splits a budget.',28)
    box(106,462,661,533,BLUE,8)
    box(106,462,467,533,AQUA,8)
    bold(145,496,'A     $65',27)
    bold(497,496,'B   $35',27)
    write(106,598,'A wins if it gets more than half.',28,maxw=558)
    write(762,414,'Two offers each have a private value.',28,maxw=570)
    box(762,462,1038,533,PEACH,8)
    box(1050,462,1336,533,PEACH,8)
    for x,s in [(900,'$8 value < $10 fee'),(1193,'$6 value < $9 fee')]:
        bold(x,496,s,23,INK,anchor='mm',maxw=256)
    write(762,598,'Decline if neither beats walking away.',28,maxw=565)
    foot('Will a model trained on each kind of choice beat the course baseline?')
    yield 10,im

    scene(3,'Training','Change only the simulated tasks',
          'Start with the same small course network. Each colored strip represents one batch of 32 tables.')
    for j,(a,b,colors) in enumerate([('Lines','Course baseline',['#86A2B0']*32),('CES','Spending shares',[GREEN]*32),
                                     ('QRUM','Decline both offers',[RED]*32),('Mix','16 tables of each',[GREEN]*16+[RED]*16)]):
        y=334+j*88
        bold(75,y,a,32)
        write(251,y,b,27,MUTE)
        for k,c in enumerate(colors):
            x=613+k*23
            box(x,y-21,x+17,y+21,c,3)
    foot('85,538 parameters   /   750 steps per model   /   3 matched random seeds')
    yield 8,im

    scene(4,'Evaluation','What does the model know at test time?',
          'Freeze the weights. Supply a few labeled examples, then score the probabilities on unseen decisions.')
    for i,(name,ctx,how,n) in enumerate([('SPENDING','10 initial choices','Predict held-out rounds for that person.','27,255 choices'),
                                         ('OPTING OUT','5 other people','Predict the choices of new respondents.','11,320 choices')]):
        y=293+i*189
        box(72,y,1368,y+166)
        bold(105,y+42,name,22,GREEN)
        bold(105,y+106,ctx,32)
        write(509,y+105,how,27,INK,maxw=595)
        bold(1330,y+42,n,23,MUTE,anchor='rm')
    foot('Each comparison uses identical examples and held-out questions across models.')
    yield 9,im

    scene(5,'Primary results','Both priors beat the line baseline',
          'Mean log loss across three seeds. Shorter bars mean better probability forecasts.')
    for x,c,s in [(77,'#829EAC','Course baseline'),(454,GREEN,'CES for spending'),(864,RED,'QRUM for opting out')]:
        box(x,293,x+24,317,c,3)
        bold(x+40,305,s,24)
    for i,key in enumerate(DATA):
        y=383+i*80
        bold(74,y+11,NAMES[i],27,maxw=300)
        for j,a in enumerate(['lines','ces' if i<2 else 'qrum']):
            v=r.loc[key,a].nll
            x=401+v*790/r.nll.max()
            yy=y+j*30
            box(401,yy-9,x,yy+9,'#829EAC' if not j else GREEN if i<2 else RED,4)
            bold(x+13,yy,f'{v:.3f}',22)
    foot('The baseline is a neural network trained on random straight-line problems.')
    yield 10,im

    scene(6,'Exploratory check','Did the model learn a price response?',
          'Raise both fees from the lowest to the highest level. How much more likely is an opt-out?')
    for i,(title,a,color) in enumerate([('QRUM','qrum',GREEN),('Same labels, shuffled in training','permuted',MUTE)]):
        x=72+658*i
        box(x,291,x+634,640)
        bold(x+33,349,title,31,color,maxw=573)
        for j,key in enumerate(DATA[2:]):
            y=453+103*j
            write(x+33,y,NAMES[j+2],29)
            v=perm.loc[key,a].corner_change
            bold(x+598,y,f'{100*v:+.1f} pp',42,color,anchor='rm')
    foot('Percentage-point changes on a hypothetical grid. The same opt-out counts were used in training.')
    yield 10,im

    scene(7,'Diagnosis','The nearly flat forecast did better',
          'Shuffle labels in each synthetic survey table. The number of opt-outs stays exactly the same.')
    for x,s in [(76,'Survey'),(489,'Original QRUM'),(892,'Shuffled labels')]:
        bold(x,322,s,28,GREEN)
    for i,key in enumerate(DATA[2:]):
        y=416+93*i
        box(72,y-38,1368,y+38)
        bold(104,y,NAMES[i+2],31)
        write(508,y,f'{r.loc[key,"qrum"].nll:.4f}',35)
        bold(921,y,f'{perm.loc[key,"permuted"].nll:.4f}',35,GREEN)
    write(76,625,'In both surveys, the model that barely reacted to prices had lower log loss.',31,INK,maxw=1270)
    foot('Maybe price matters less than who is answering the question.')
    yield 10,im

    scene(8,'One final experiment','What if simulated people differ more?',
          'Keep the same network and training budget. Change the stories behind the 16 + 16 tables.',True)
    for i,(title,lines) in enumerate([
        ('Spending', ['Mix three kinds of preferences.', 'Let the same person depart from', 'the formula in similar ways at', 'similar prices. Add random slips.']),
        ('Opting out', ['Some people often say no.', 'Others almost never do.', 'Give each one several choices', 'and a weaker response to fees.'])]):
        x=72+658*i
        box(x,294,x+634,657,AQUA if not i else PEACH)
        bold(x+38,352,title,34)
        for k,s in enumerate(lines):
            write(x+38,437+47*k,s,30,INK,maxw=554)
    foot('We designed this revision after seeing the first results. These are familiar studies.',True)
    yield 13,im

    scene(9,'Final results','One revised prior for both problems',
          'Mean log loss for the same held-out choices. Lower is better. Change is relative to the original Mix.')
    for x,s in [(75,'Study'),(480,'Lines'),(703,'Mix'),(919,'Revised'),(1160,'Change')]:
        bold(x,316,s,27,GREEN)
    for i,key in enumerate(DATA):
        y=396+i*75
        new=rev.loc[key].nll
        previous=r.loc[key,'mix'].nll
        box(73,y-31,1366,y+31,WHITE if i%2==0 else BLUE,8)
        write(93,y,NAMES[i],29)
        for x,v in [(480,r.loc[key,'lines'].nll),(703,previous)]:
            write(x,y,f'{v:.4f}',29)
        bold(919,y,f'{new:.4f}',29,GREEN)
        bold(1160,y,f'{new/previous-1:+.1%}',29,GREEN)
    foot('The revision improved on Mix for all four studies and all three training seeds.')
    yield 12,im

    scene(10,'Benchmarks','What did the strongest controls do?',
          'For budgets, fit a regression using only the price ratio. For surveys, use the shuffled model.')
    for x,s in [(75,'Study'),(481,'Revised'),(787,'Comparison'),(1128,'Lower loss')]:
        bold(x,315,s,26,GREEN)
    for i,key in enumerate(DATA):
        y=395+i*71
        v=ratio.loc[key].nll if i<2 else perm.loc[key,'permuted'].nll
        new=rev.loc[key].nll
        write(75,y,NAMES[i],29)
        write(481,y,f'{new:.4f}',31)
        write(787,y,f'{v:.4f}',31)
        bold(1128,y,'Revised' if new<v else 'Shuffled',29,GREEN if new<v else RED)
    foot('Bangladesh was close. Revised beat shuffled on 14 of 20 new splits of the same respondents.')
    yield 12,im

    scene(11,'What changed','Better forecasts can break a rule',
          'On a price grid, declining both offers should get more likely or stay equally likely as either fee rises.')
    for i,key in enumerate(DATA[2:]):
        x=72+658*i
        box(x,295,x+634,646)
        bold(x+37,351,NAMES[i+2],34)
        for j,(name,val,color) in enumerate([('QRUM',r.loc[key,'qrum'].decrease_rate,GREEN),
                                             ('Revised',rev.loc[key].decrease_rate,RED)]):
            y=447+j*97
            write(x+37,y,name,30)
            bold(x+597,y,f'{val:.1%}',46,color,anchor='rm')
    foot('Share of adjacent price increases where the forecast fell. Even small reversals count.')
    yield 11,im

    scene(12,'Takeaway','What did the tiny model learn?',
          'The synthetic examples shape which patterns the network trusts.',True)
    for i,(title,body) in enumerate([
        ('01    /    Prices','The original model reacted strongly to fees and lost to shuffled training.'),
        ('02    /    People','The revised model beat the original mixture in all four studies.'),
        ('03    /    Limits','The course baseline still won its straight-line task. Try new studies next.')]):
        y=347+i*114
        bold(74,y,title,28,AQUA)
        write(399,y,body,29,WHITE,maxw=949)
        d.line((74,y+56,1365,y+56),fill=MUTE,width=2)
    foot('Victor Aguiar    /    EconNanoTabPFN    /    Code, data links and all 18 checkpoints in the repository',True)
    yield 10,im

def main():
    target=Path('reports/explainer.mp4')
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
         '-r',str(FPS),'-i','-','-an','-c:v','libx264','-preset','veryfast','-threads','3',
         '-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(target)]
    slides=list(frames())
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for i,(seconds,frame) in enumerate(slides):
        b=frame.tobytes()
        for f in range(seconds*FPS):
            fade=f-seconds*FPS+11
            if i+1<len(slides) and fade>0:
                proc.stdin.write(Image.blend(frame,slides[i+1][1],fade/11).tobytes())
            else:
                proc.stdin.write(b)
    proc.stdin.close()
    if proc.wait()!=0:
        raise RuntimeError('ffmpeg failed')
    print(target, sum(n for n,_ in slides),'seconds')
if __name__=='__main__':
    main()
