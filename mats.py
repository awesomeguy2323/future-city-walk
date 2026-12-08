from lib import *
M={}
def build():
    # ---- granite paving, damp after rain
    g=G('granite'); p=g.P; x,y,z=p.xyz; tone=g.at('tone'); tn2=g.wn(g.v(tone,tone*7.3,3.1))
    crys=g.vor(g.vm('ADD',p,g.noise(p,90.,2.,col=True)*.004),210.,k=1).xyz[0]; fine=g.noise(p,700.,2.,.6)
    base=g.mix(g.rmp(crys,.25,.75,ty='LINEAR'),(.17,.163,.157),(.50,.475,.445)); base=g.mix(g.rmp(crys,.86,.90),base,(.035,.034,.034)); base=g.mix(g.rmp(crys,.0,.12,1.,0.),base,(.56,.49,.43))
    base=g.mul(base,g.grey(.72+fine*.56)); warm=g.mix(tn2,(.86,.90,.98),(1.10,.98,.84)); base=g.mul(base,warm); base=g.mul(base,g.grey(.62+tone*.62))
    bl=g.noise(p,1.1,4.,.6); base=g.mul(base,g.grey(g.rmp(bl,.3,.7,.74,1.06)))
    gum=g.vor(p,2.3,k=0); gm=g.rmp(gum+g.noise(p,30.,2.)*.03,.030,.050,1.,0.)*g.rmp(g.wn((g.vor(p,2.3,k=2))),.45,.5); base=g.mix(gm*.55,base,(.03,.029,.028))
    wl=z+(g.noise(p,2.4,4.,.6)-.5)*.0085+(g.noise(p,26.,3.)-.5)*.0016
    damp=g.rmp(wl,-.0048,.0030,1.,0.); wet=g.rmp(wl,-.0056,-.0022,1.,0.)
    base=g.mul(base,g.grey(1.-damp*.47)); ro=g.rmp(damp,0.,1.,.60,.17,'LINEAR')-wet*.09+(g.noise(p,55.,3.)-.5)*.16
    b=g.bump(g.noise(p,260.,3.,.65)*.55+g.noise(p,38.,3.)*.6,.55,.0016); 
    nrm=g.o(g.N('ShaderNodeMix',{0:damp*.62,4:b,5:g.geo(1)},data_type='VECTOR'),1)
    M['granite']=g.out(g.pbr(col=base,ro=ro.clip(),n=nrm,ior=1.5,coat=wet*.8,coatr=.03))
    # joint sand / generic dark
    g=G('joint'); M['joint']=g.out(g.pbr(col=g.mix(g.noise(g.P,300.),(.02,.018,.016),(.09,.08,.07)),ro=.6))
    # puddle water: thin film, fresnel mirror over transparent
    g=G('puddle'); p=g.P; n=g.bump(g.noise(p,3.2,2.)+g.noise(p,17.,2.)*.10,.16,.004); f=g.fres(1.33,n)
    M['puddle']=g.out(g.mixs(f,g.transp((.93,.925,.90)),g.gloss((1,1,1),.012,n)))
    g=G('puddle2'); p=g.P; n=g.bump(g.noise(p,3.2,2.)+g.noise(p,17.,2.)*.10,.16,.004); n=g.bump(g.noise(p,3.2,2.)+g.noise(p,17.,2.)*.10,.05,.004); f=g.fres(1.33,n); a=g.rmp(g.at('d')+(g.noise(p,9.,4.,.6)-.5)*.0030,.0,.0011); M['puddle2']=g.out(g.mixs(f*a,g.transp(g.mix(a,(1,1,1),(.86,.85,.82))),g.gloss((1,1,1),.012,n)))
    # white architectural GRC/painted steel
    for nm,col,hz in(('white',(.80,.785,.755),False),('whitef',(.78,.765,.735),True)):
        g=G(nm); p=g.P; q=g.vm('MULTIPLY',p,(5.,5.,.22)); st=g.noise(q,1.6,4.,.65); bl=g.noise(p,.9,3.)
        c=g.mul(g.grey(1.),g.mix(g.rmp(st,.52,.80),(1,1,1),(.80,.77,.72))); c=g.mul(c,col); c=g.mul(c,g.grey(g.rmp(bl,.3,.7,.90,1.02)))
        if not hz:
            zz=p.xyz[2]; gr=g.rmp(zz+(g.noise(p,4.,4.)-.5)*.5,-.1,.55,.75,0.); c=g.mix(gr,c,(.22,.19,.155)); n=g.bump(g.noise(p,160.,3.)*.5+g.noise(p,9.,2.),.12,.004)
            c=g.mul(c,g.grey(g.rmp(g.noise(p,45.,4.,.7),.28,.36,.86,1.))); c=g.mul(c,g.grey(1.-((zz/1.42+.13).frac()<.006)*.26))
            M[nm]=g.out(g.pbr(col=c,ro=g.rmp(g.noise(p,3.,4.),.2,.8,.24,.48),n=n))
        else: M[nm]=g.out(g.pbr(col=c,ro=.42),haze=True)
    # concrete fair-faced
    g=G('conc'); p=g.P; c=g.mix(g.noise(p,1.3,5.,.6),(.30,.285,.265),(.47,.455,.43)); c=g.mul(c,g.grey(g.rmp(g.vor(p,26.),.04,.10,.5,1.))); dr=g.noise(g.vm('MULTIPLY',p,(4.,4.,.25)),1.5,4.); c=g.mul(c,g.mix(g.rmp(dr,.5,.75),(1,1,1),(.62,.58,.52)))
    M['conc']=g.out(g.pbr(col=c,ro=.62,n=g.bump(g.noise(p,90.,4.),.2,.004)))
    g=G('concf'); p=g.P; c=g.mix(g.noise(p,.05,5.,.6),(.26,.25,.235),(.42,.41,.39)); M['concf']=g.out(g.pbr(col=c,ro=.7),haze=True)
    g=G('quay'); p=g.P; br=g.wn(g.vm('FLOOR',g.vm('MULTIPLY',p,(.5,.5,1.2)))); z=p.xyz[2]; c=g.mul(g.mix(br,(.20,.19,.175),(.32,.305,.28)),g.grey(g.rmp(g.noise(p,.4,4.),.3,.7,.7,1.1))); c=g.mix(g.rmp(z+(g.noise(p,.8,4.)-.5)*1.2,-3.6,-2.4,1.,0.),c,(.035,.045,.03)); M['quay']=g.out(g.pbr(col=c,ro=.5),haze=True)
    # metals
    g=G('steel'); p=g.obj; r=g.noise(g.vm('MULTIPLY',p,(1.,1.,1.)),30.,4.); M['steel']=g.out(g.pbr(col=(.58,.57,.55),me=1.,ro=g.rmp(r,.3,.7,.22,.40)))
    g=G('bronze'); p=g.P; r=g.noise(p,14.,5.); M['bronze']=g.out(g.pbr(col=g.mix(g.rmp(r,.4,.75),(.30,.205,.125),(.17,.12,.085)),me=1.,ro=g.rmp(r,.3,.7,.26,.46)))
    g=G('dark'); M['dark']=g.out(g.pbr(col=(.018,.018,.02),ro=g.rmp(g.noise(g.P,22.,4.),.3,.7,.28,.5)))
    g=G('rubber'); M['rubber']=g.out(g.pbr(col=(.012,.012,.012),ro=.75))
    # balustrade / canopy glass (thin, single sheet, dusty with dried rain marks)
    for nm,tint,hi in(('glass',(.90,.945,.925),1),('canopy',(.80,.86,.84),1),('shop',(.90,.93,.92),0)):
        g=G(nm); p=g.P; f=g.fres(1.5); d=g.vor(p,34.); spots=g.rmp(d,.10,.22,1.,0.)*g.rmp(g.noise(p,2.2,3.),.45,.65); dust=g.noise(p,1.7,5.,.65)
        n=g.bump(g.noise(p,.9,2.),.05 if nm!='canopy' else .012,.02); refl=g.gloss((1,1,1),.0,n) if nm=='shop' else g.gloss((1,1,1),.004,n)
        sh=g.mixs((f*1.25+.02).clip(),g.transp(tint),refl); dr=(g.rmp(dust,.35,.8)*(.055 if nm!='canopy' else .14)+spots*(.05 if hi else .012)); M[nm]=g.out(g.mixs(dr,sh,g.adds(g.diff((.25,.25,.24)),g.transl((.25,.25,.23)))))
        M[nm].surface_render_method='BLENDED'
    # timber
    g=G('wood'); p=g.P; id=g.at('a'); q=g.vm('ADD',p,g.v(id*13.,id*31.,id*7.)); fb=g.noise(g.vm('MULTIPLY',q,(30.,1.2,30.)),2.,5.,.62,.6); ln=g.noise(g.vm('MULTIPLY',q,(130.,3.,130.)),1.5,3.)
    c=g.mix(g.rmp(fb,.3,.72),(.10,.052,.026),(.36,.21,.115)); c=g.mul(c,g.grey(.72+id*.5)); c=g.mix(.22,c,(.20,.185,.165)); M['wood']=g.out(g.pbr(col=c,ro=g.rmp(ln,.3,.7,.40,.62),n=g.bump(ln,.35,.0015)))
    # soil
    g=G('soil'); p=g.P; M['soil']=g.out(g.pbr(col=g.mix(g.noise(p,60.,4.),(.012,.009,.006),(.07,.048,.03)),ro=.95,n=g.bump(g.noise(p,55.,4.),1.,.03)))
    # bark
    g=G('bark'); p=g.obj; q=g.vm('MULTIPLY',p,(1.,1.,.28)); b=g.noise(q,26.,5.,.68,.4); c=g.mix(g.rmp(b,.3,.7),(.055,.042,.032),(.23,.185,.145)); c=g.mix(g.rmp(g.noise(p,3.,3.),.55,.75)*.5,c,(.16,.17,.10)); M['bark']=g.out(g.pbr(col=c,ro=.85,n=g.bump(b,.9,.02)))
    # leaves: cuticle + translucency
    def leaf(nm,c1,c2,tc,hz=False,ro=.42):
        g=G(nm); a=g.at('a'); r=g.oid; c=g.mix(a,c1,c2); c=g.hsv(c,.485+r*.03,1.,.80+g.wn(g.v(a*9.,r*5.,1.))*.45)
        t=g.hsv(g.mix(a,tc,tuple(q*.75 for q in tc)),.49+r*.02,1.,1.); b=g.pbr(col=c,ro=ro,sp=.45); sh=g.mixs(.46,b,g.transl(t)); M[nm]=g.out(sh,haze=hz)
    leaf('leaf',(.035,.075,.014),(.085,.125,.022),(.30,.36,.035)); leaf('leaf2',(.030,.066,.018),(.06,.105,.03),(.20,.30,.04)); leaf('leaff',(.032,.066,.016),(.085,.115,.026),(.22,.28,.04),True)
    leaf('grass',(.085,.115,.035),(.20,.185,.07),(.36,.36,.10)); leaf('fern',(.028,.075,.016),(.05,.11,.02),(.20,.34,.03)); leaf('dry',(.20,.10,.03),(.34,.20,.05),(.40,.22,.04),ro=.5)
    leaf('petal',(.30,.14,.52),(.48,.24,.66),(.45,.22,.62)); leaf('petalw',(.80,.74,.66),(.85,.62,.55),(.75,.66,.55))
    # emissive
    for nm,c,s in(('ledw',(1.,.86,.66),9.),('ledc',(.45,.92,1.),5.),('warm',(1.,.62,.30),6.5),('red',(1.,.05,.03),8.)):
        g=G(nm); M[nm]=g.out(g.em(c,s),nolight=nm!='warm')
    # tower curtain wall
    def tglass(nm,tint,lit,spand):
        g=G(nm); uv=g.uv; u,v,_=uv.xyz; iu,iv=u.floor(),v.floor(); fu,fv=u.frac(),v.frac(); r=g.N('ShaderNodeTexWhiteNoise',{0:g.v(iu,iv,g.oid*91.)},noise_dimensions='3D'); rv=g.o(r,0); rc=g.o(r,1); r1,r2,r3=rc.xyz
        room=g.wn(g.v((u/3.).floor(),iv,g.oid*37.)); p=g.P
        blind=g.m('GREATER_THAN',fv,1.-g.rmp(r2,.35,1.,0.,.85,'LINEAR'))*(r1<.55)
        inter=g.mix(r3,(.010,.012,.014),(.05,.052,.05)); inter=g.mix(blind,inter,(.22,.21,.19)); ceil=g.rmp(fv,.70,.95)*.10; inter=g.mix(ceil,inter,(.20,.17,.13))
        islit=(room<lit); emi=islit*g.rmp(fv,0.,1.,.10,.65)*(1.-blind*.6)*(.4+r2)
        n=g.vm('ADD',g.geo(1),g.vm('MULTIPLY',g.vm('SUBTRACT',rc,(.5,.5,.5)),.012)); wob=g.noise(g.v(u*.5,v*.6,r1*9.),1.3,2.,col=True); n=g.vm('NORMALIZE',g.vm('ADD',n,g.vm('MULTIPLY',g.vm('SUBTRACT',wob,(.5,.5,.5)),.020)))
        F=g.fres(1.5,n); rf=(.13+F*1.0).clip(); sh=g.mixs(rf,g.adds(g.diff(inter),g.em((1.,.70,.40),emi*.55)),g.gloss(tint,.015,n))
        sp=(fv<spand); fr=g.m('MAXIMUM',sp,(g.m('LESS_THAN',fu,.05)))
        sh=g.mixs(fr,sh,g.pbr(col=g.mix(sp,(.10,.10,.10),(.34,.335,.32)),ro=.38,me=.35)); M[nm]=g.out(sh,haze=True)
    tglass('tg1',(.86,.92,.95),.10,.10); tglass('tg2',(.95,.88,.78),.14,.16); tglass('tg3',(.72,.84,.90),.07,.0)
    # canal water
    g=G('water'); tm=g.N('ShaderNodeValue'); tm.name='time'; t=g.o(tm); p=g.vm('ADD',g.P,g.v(t*.35,t*-.22,t*.45)); x,y,z=p.xyz; d=g.o(g.N('ShaderNodeCameraData'),2); h=g.noise(g.v(x*1.,y*.8,t*.5),.33,3.,.55)*1.0+g.noise(p,1.4,3.,.6,.4)*.30+g.noise(p,5.5,2.)*.05; am=g.rmp(d,20.,400.,.55,.28); n=g.bump(h,am,.55)
    f=g.fres(1.33,n); M['water']=g.out(g.mixs(f,g.pbr(col=(.012,.040,.040),ro=.35,sp=0.),g.gloss((.96,.98,1.),g.rmp(d,20.,600.,.03,.16),n)),haze=True)
    # floor terrazzo interior, fabric
    g=G('terr'); p=g.P; c=g.mix(g.rmp(g.vor(p,60.,k=1).xyz[0],.7,.75),(.42,.39,.35),(.16,.13,.11)); M['terr']=g.out(g.pbr(col=c,ro=.12))
    g=G('wallw'); M['wallw']=g.out(g.pbr(col=(.30,.265,.225),ro=.6))
    for nm,c in(('fabA',(.40,.10,.05)),('fabB',(.05,.10,.16)),('fabC',(.48,.42,.33))): g=G(nm); M[nm]=g.out(g.pbr(col=c,ro=.85,sheen=.3))
    g=G('paintw'); p=g.obj; M['paintw']=g.out(g.pbr(col=(.80,.80,.79),ro=g.rmp(g.noise(p,4.,4.),.3,.7,.22,.36),coat=.7,coatr=.05))
    g=G('pearl'); M['pearl']=g.out(g.pbr(col=(.74,.75,.76),ro=.30,me=.15,coat=1.,coatr=.04),haze=True)
    g=G('tint'); M['tint']=g.out(g.pbr(col=(.008,.010,.012),ro=.03,coat=1.,coatr=.02))
    g=G('paver2'); p=g.P; c=g.mix(g.noise(p,.2,5.),(.22,.21,.195),(.34,.325,.30)); M['paver2']=g.out(g.pbr(col=c,ro=.5),haze=True)
    return M
