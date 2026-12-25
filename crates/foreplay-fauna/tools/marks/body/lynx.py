# A Canada lynx that stands, from the side, facing left. The places are pixels of
# a grid picture that chain.py cut from the photograph.
at(metre=0.00065, middle=760, ground=1305, neck=(440, 560), up=(-0.55, -0.835), long=230)
note('One even trunk: its height at every place is that of a standing lynx')
note('photographed from the side, less the hair.')
# x, top and bottom of the outline with its hair, width over depth
T=[('CHEST',430,430,838,.70),('CHEST',500,400,848,.70),('CHEST',580,397,852,.72),('CHEST',660,414,852,.75),('CHEST',740,423,845,.78),
   ('LOIN',820,425,835,.80),('LOIN',900,423,822,.80),('LOIN',980,417,805,.80),('LOIN',1060,412,785,.82),
   ('PELVIS',1120,414,765,.88),('PELVIS',1165,428,735,.92),('PELVIS',1190,446,715,.95)]
UP,DOWN=32,28
c=[(b,x,(t+UP+l-DOWN)/2,(l-DOWN-t-UP)/2,w) for b,x,t,l,w in T]
for p,q in zip(c,c[1:]): row(f'Mid({p[0]})',(p[1],p[2]),(q[1],q[2]),p[3],q[3],(p[4]+q[4])/2,.020)
note('The neck, as thick as the chest is deep, runs into the ruff.')
row('Mid(CHEST)',(450,600),(375,535),165,150,.72,.030,True)
row('Mid(NECK)',(375,535),(335,430),150,132,.76,.030,True)
row('Mid(NAPE)',(335,430),(285,310),132,108,.84,.030,True)
note('Shoulder blade, upper arm and forearm.')
row('Fore(0)',(530,480),(405,665),58,64,.62,.060,False,(.040,.060))
row('Fore(1)',(405,665),(500,810),64,64,.64,.060,False,(.058,.060))
row('Fore(1)',(530,640),(520,820),66,58,.60,.040,False,(.052,.060))
row('Fore(2)',(478,840),(474,1000),66,50,.88,.022,False,(.062,.060))
row('Fore(2)',(474,1000),(474,1150),50,40,.96,.004,False,(.060,.057))
row('Fore(3)',(474,1150),(462,1245),40,40,1.04,.004,False,(.057,.056))
note('Thigh, shin and the long foot.')
row('Hind(1)',(1180,612),(1050,740),80,72,.68,.060,False,(.048,.062))
row('Hind(1)',(1190,620),(1135,815),84,60,.74,.050,False,(.050,.066))
row('Hind(2)',(1025,770),(1115,905),56,53,.76,.040,False,(.063,.064))
row('Hind(2)',(1115,905),(1228,1015),54,40,.86,.006,False,(.064,.060))
row('Hind(3)',(1230,1025),(1190,1240),41,39,1.02,.006,False,(.062,.060))
note('A stub of a tail.')
row('Mid(TAIL)',(1262,560),(1296,660),36,30,1.0,.020)
SPINE=[m(1130,475),m(770,480),m(440,560),m(340,430,True),m(290,290,True),m(75,325,True)]
RUMP=m(1262,555);TAIL=[m(1262,560),m(1300,680)]
FORE=[m(545,440,False,.036),m(365,690,False,.060),m(530,840,False,.062),m(480,1165,False,.057),m(455,1258,False,.056),[.056,0.0,(760-340)*0.00065]]
HIND=[m(1190,540,False,.048),m(970,750,False,.066),m(1245,1025,False,.062),m(1185,1262,False,.060),[.060,0.0,(760-1060)*0.00065]]
