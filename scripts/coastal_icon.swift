// SPDX-License-Identifier: GPL-3.0-only
// Original illustrations for the local player bundles.
import Foundation
import CoreGraphics
import ImageIO
import UniformTypeIdentifiers

let out = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
let rgb = CGColorSpace(name: CGColorSpace.sRGB)!
func color(_ v: UInt32, _ opacity: CGFloat = 1) -> CGColor {
    let channels = [v >> 16, (v >> 8) & 255, v & 255].map { CGFloat($0)/255 }
    return CGColor(colorSpace: rgb, components: channels + [opacity])!
}
func render(_ size: Int, _ scale: Int) throws {
    let width = size*scale
    let g = CGContext(data: nil, width: width, height: width, bitsPerComponent: 8,
        bytesPerRow: 0, space: rgb, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
    let unit = CGFloat(width)/1024
    g.scaleBy(x: unit, y: unit)
    g.setLineCap(.round)
    g.setLineJoin(.round)
    let square = CGPath(roundedRect: CGRect(x: 100, y: 100, width: 824, height: 824),
                        cornerWidth: 188, cornerHeight: 188, transform: nil)
    func line(_ a: CGPoint, _ b: CGPoint, _ c: CGColor, _ w: CGFloat) {
        g.move(to: a)
        g.addLine(to: b)
        g.setStrokeColor(c)
        g.setLineWidth(w)
        g.strokePath()
    }
    func gradient(_ colors: [CGColor], _ y: CGFloat, _ end: CGFloat) {
        let ramp = CGGradient(colorsSpace: rgb, colors: colors as CFArray, locations: nil)!
        g.drawLinearGradient(ramp, start: CGPoint(x: 512, y: y), end: CGPoint(x: 512, y: end),
                             options: [.drawsBeforeStartLocation, .drawsAfterEndLocation])
    }
    func point(_ r: CGFloat, _ angle: CGFloat) -> CGPoint {
        return CGPoint(x: 512+r*cos(angle), y: 482+r*sin(angle))
    }
    g.saveGState()
    g.setShadow(offset: CGSize(width: 0,height: -11), blur: 26, color: color(0x061b22,0.44))
    g.addPath(square)
    g.setFillColor(color(0x0e1821))
    g.fillPath()
    g.restoreGState()
    g.addPath(square)
    g.clip()
    let gold = color(0xffd183)
    func polygon(_ points:[CGPoint], _ tint:CGColor) {
        g.addLines(between:points)
        g.closePath()
        g.setFillColor(tint)
        g.fillPath()
    }
    if CommandLine.arguments.last == "Harbor" {
        gradient([color(0x246581),color(0x143347),color(0x071a2d)],932,120)
        let cream = color(0xfff6d3)
        for i in 0..<2 {
            let r=CGFloat(172+i*64)
            g.setStrokeColor(color(0x89fff0,0.22))
            g.setLineWidth(i==0 ? 10 : 6)
            g.strokeEllipse(in:CGRect(x:512-r,y:638-r,width:2*r,height:2*r))
        }
        for sign in [-1,1] {
            let s=CGFloat(sign)
            line(CGPoint(x:512+110*s,y:634),CGPoint(x:512+320*s,y:720),gold,18)
            line(CGPoint(x:512+114*s,y:620),CGPoint(x:512+322*s,y:574),color(0x76e5e7),10)
        }
        polygon([CGPoint(x:441,y:568),CGPoint(x:583,y:568),CGPoint(x:627,y:264),CGPoint(x:397,y:264)],cream)
        polygon([CGPoint(x:529,y:568),CGPoint(x:583,y:568),CGPoint(x:627,y:264),CGPoint(x:566,y:264)],color(0xe08a50))
        polygon([CGPoint(x:428,y:468),CGPoint(x:597,y:468),CGPoint(x:606,y:402),CGPoint(x:418,y:402)],color(0xe45c45))
        line(CGPoint(x:411,y:556),CGPoint(x:613,y:556),gold,29)
        g.setFillColor(gold)
        g.fill(CGRect(x:458,y:578,width:108,height:104))
        polygon([CGPoint(x:415,y:703),CGPoint(x:512,y:787),CGPoint(x:609,y:703)],color(0xff744c))
        for j in 0..<3 {
            let y=CGFloat(280-j*39)
            for i in 0...58 {
                let x=CGFloat(164+i*12)
                let pt=CGPoint(x:x,y:y+sin(x*0.022+CGFloat(j)*0.7)*16)
                if i==0 {g.move(to:pt)} else {g.addLine(to:pt)}
            }
            g.setStrokeColor(color(0x89fff0,1-CGFloat(j)*0.18))
            g.setLineWidth(22)
            g.strokePath()
        }
    } else if CommandLine.arguments.last == "Cliff" {
        gradient([color(0x221935),color(0x9b4768),color(0xfa9565)],954,255)
        g.setFillColor(gold)
        g.fillEllipse(in:CGRect(x:218,y:463,width:316,height:316))
        polygon([CGPoint(x:80,y:498),CGPoint(x:329,y:416),CGPoint(x:534,y:532),CGPoint(x:646,y:712),CGPoint(x:736,y:726),CGPoint(x:958,y:555),CGPoint(x:958,y:63),CGPoint(x:62,y:63)],color(0x401f3d))
        polygon([CGPoint(x:63,y:435),CGPoint(x:318,y:435),CGPoint(x:388,y:72),CGPoint(x:63,y:72)],color(0x181f31))
        polygon([CGPoint(x:410,y:72),CGPoint(x:546,y:632),CGPoint(x:846,y:654),CGPoint(x:941,y:579),CGPoint(x:941,y:72)],color(0x142232))
        polygon([CGPoint(x:546,y:632),CGPoint(x:649,y:607),CGPoint(x:501,y:107),CGPoint(x:430,y:155)],color(0xc76352))
        let rope=color(0xffdfa0)
        line(CGPoint(x:724,y:644),CGPoint(x:724,y:819),rope,15)
        polygon([CGPoint(x:731,y:813),CGPoint(x:843,y:783),CGPoint(x:731,y:749)],color(0x93f2df))
        for i in 0..<7 {
            let at=CGPoint(x:311+CGFloat(i*34),y:306+CGFloat(i*54))
            let dx=CGFloat(44)
            line(CGPoint(x:at.x-dx,y:at.y+28),CGPoint(x:at.x+dx,y:at.y-28),rope,16)
        }
        for s in [-1,1] {
            let dx=CGFloat(s*56)
            let dy=CGFloat(-s*35)
            line(CGPoint(x:284+dx,y:261+dy),CGPoint(x:542+dx,y:674+dy),rope,21)
        }
    } else if CommandLine.arguments.last == "Mill" {
        gradient([color(0x225452),color(0x0c2e35),color(0x081825)],968,93)
        let hub = CGPoint(x: 512, y: 524)
        func rim(_ size: CGFloat,_ w:CGFloat,_ tint: CGColor){
            let box = CGRect(x:hub.x-size/2,y:hub.y-size/2,width:size,height:size)
            g.setStrokeColor(tint)
            g.setLineWidth(w)
            g.strokeEllipse(in: box)
        }
        g.setLineCap(.round)
        rim(537,29,color(0xcc793b))
        for i in 0..<12 {
            let angle=CGFloat(i)*CGFloat.pi/6
            let dx=cos(angle),dy=sin(angle)
            line(hub, CGPoint(x:hub.x+dx*269,y:hub.y+dy*269), gold,20)
            let edge=CGPoint(x:hub.x+dx*309,y:hub.y+dy*309)
            line(CGPoint(x:edge.x+dy*47,y:edge.y-dx*47),CGPoint(x:edge.x-dy*47,y:edge.y+dx*47), gold,34)
        }
        rim(570,19,color(0xffe7a6))
        g.setFillColor(color(0x103139));g.fillEllipse(in:CGRect(x:340,y:352,width:344,height:344))
        rim(329,15,color(0xffe4a1))
        g.setFillColor(color(0xe85838))
        g.fillEllipse(in:CGRect(x:405,y:410,width:128,height:174))
        g.fillEllipse(in:CGRect(x:491,y:414,width:128,height:167))
        line(CGPoint(x:510,y:558),CGPoint(x:496,y:616),color(0xffdeb4),14)
        g.move(to:CGPoint(x:516,y:591))
        g.addQuadCurve(to:CGPoint(x:598,y:645),control:CGPoint(x:530,y:651))
        g.addQuadCurve(to:CGPoint(x:516,y:591),control:CGPoint(x:572,y:585))
        g.setFillColor(color(0x8cd499));g.fillPath()
        for j in 0..<3 {
            let y=CGFloat(230-j*29)
            for i in 0...56 {
                let x=CGFloat(176+i*12)
                let pt=CGPoint(x:x,y:y+sin(x*0.025+CGFloat(j)*0.68)*13)
                if i==0 {g.move(to:pt)} else {g.addLine(to:pt)}
            }
            g.setStrokeColor(color(0x6edfd0,1-CGFloat(j)*0.24));g.setLineWidth(14);g.strokePath()
        }
    } else if CommandLine.arguments.last == "Wayfarer" {
        gradient([color(0x0b2f35),color(0x101625),color(0x081727)],954,130)
        let glow = CGGradient(colorsSpace: rgb, colors: [color(0x5ac5a4,0.68),
            color(0x108688,0)] as CFArray, locations: nil)!
        g.drawRadialGradient(glow, startCenter: CGPoint(x:512,y:512),startRadius:1,
                             endCenter:CGPoint(x:512,y:512),endRadius:375,options:[])
        let light=color(0xffecbc)
        func shape(_ coords:[(CGFloat,CGFloat)],_ c:CGColor,_ w:CGFloat) {
            for (i,q) in coords.enumerated() {
                let at=CGPoint(x:q.0,y:q.1)
                if i==0 {g.move(to:at)} else {g.addLine(to:at)}
            }
            g.closePath()
            g.setLineJoin(.round)
            if w>0 {g.setLineWidth(w);g.setStrokeColor(c);g.strokePath()}
            else {g.setFillColor(c);g.fillPath()}
        }
        for d in [CGFloat(145),174]{
            let a=1024-2*d
            g.addEllipse(in:CGRect(x:d,y:d,width:a,height:a))
            g.setLineWidth(d==145 ? 8:4)
            g.setStrokeColor(color(0xc3f9ed,0.38))
            g.strokePath()
        }
        shape([(512,826),(689,512),(512,198),(335,512)],gold,33)
        shape([(335,683),(689,341),(689,683),(335,341)],light,28)
        for x in [CGFloat(234),790]{
            shape([(x,584),(x+37,512),(x,440),(x-37,512)],gold,0)
        }
        shape([(512,576),(563,512),(512,448),(461,512)],color(0xf4fff2),0)
    } else if CommandLine.arguments.last == "Fernbank" {
        gradient([color(0x101827), color(0x0b333f), color(0x081524)],940,103)
        let glow = CGGradient(colorsSpace: rgb, colors: [color(0x3cbcb2,0.58),
            color(0x0c566c,0)] as CFArray, locations: nil)!
        g.drawRadialGradient(glow, startCenter: CGPoint(x: 512,y: 494),startRadius: 26,
                             endCenter: CGPoint(x: 512,y: 494),endRadius: 430,options: [])
        func facet(_ points:[(CGFloat,CGFloat)], _ tint:CGColor) {
            g.beginPath()
            for (i,p) in points.enumerated() {
                let at = CGPoint(x:p.0,y:p.1)
                if i == 0 {g.move(to:at)} else {g.addLine(to:at)}
            }
            g.closePath()
            g.setFillColor(tint)
            g.fillPath()
        }
        if width >= 48 {
            for i in 0...4 {
                let d=CGFloat(i)*36
                g.addEllipse(in:CGRect(x:174+d,y:174+d,width:676-d*2,height:676-d*2))
                g.setStrokeColor(color(0xb7ffed,0.18-CGFloat(i)*0.023))
                g.setLineWidth(i==0 ? 6 : 3)
                g.strokePath()
            }
        }
        let lit = color(0xffecbc)
        let amber = color(0xe9a447)
        g.saveGState()
        g.setShadow(offset:CGSize(width:0,height:-13),blur:19,color:color(0x071725,0.7))
        facet([(285,683),(417,761),(417,267),(285,341)],gold)
        facet([(607,761),(739,683),(739,341),(607,267)],gold)
        g.restoreGState()
        facet([(285,683),(417,761),(369,670),(314,637)],lit)
        facet([(607,761),(739,683),(710,637),(655,670)],lit)
        facet([(285,341),(369,386),(417,267)],amber)
        facet([(607,267),(655,386),(739,341)],amber)
        facet([(369,670),(417,761),(417,267),(369,386)],color(0xc17b30))
        facet([(607,761),(655,670),(655,386),(607,267)],color(0xc17b30))
        facet([(331,511),(512,579),(693,511),(512,445)],color(0x103243))
        facet([(335,511),(477,524),(512,666),(547,524),(689,511),(547,497),
               (512,355),(477,497)],lit)
        facet([(512,666),(547,524),(689,511),(512,511)],gold)
        facet([(512,511),(547,497),(512,355)],amber)
        facet([(335,511),(512,511),(477,497)],amber)
        facet([(512,546),(535,511),(512,476),(489,511)],color(0xffffff))
    } else {
    gradient([color(0x0c1727), color(0x163246), color(0x245055)],923,380)
    let glow = CGGradient(colorsSpace: rgb, colors: [color(0xff985e,0.57),color(0xfe8f48,0)] as CFArray, locations: nil)!
    g.drawRadialGradient(glow,startCenter: point(0,0),startRadius: 0,
                         endCenter: point(0,0),endRadius: 367,options: [])
    let ticks = width < 60 ? 8 : 14
    for i in 0...ticks {
        let angle = CGFloat(i) * .pi/CGFloat(ticks)
        let long = i % 2 == 0
        line(point(190,angle), point(long ? 305 : 259, angle),
             long ? color(0xffdb95) : color(0xffaa65), width < 60 ? 28 : (long ? 22 : 13))
    }
    g.saveGState()
    g.addEllipse(in: CGRect(x: 361, y: 331, width: 302, height: 302))
    g.clip()
    gradient([color(0xffefb7),color(0xffc465),color(0xff875b)],633,475)
    g.restoreGState()
    g.saveGState()
    g.clip(to: CGRect(x: 0,y: 0,width: 1024,height: 475))
    gradient([color(0x24616c),color(0x11293b),color(0x080e19)],476,100)
    for i in 0..<9 {
        let y = CGFloat(434-i*37)
        g.move(to: CGPoint(x: 40,y: y))
        for j in 1...40 {
            let x = CGFloat(40+24*j)
            let v = 11*sin(x*0.009+y*0.021)+6*sin(x*0.017-y*0.047)
            g.addLine(to: CGPoint(x: x,y: y+v))
        }
        g.setStrokeColor(color(0x61d3d6,0.21))
        g.setLineWidth(6)
        g.strokePath()
    }
    g.restoreGState()
    line(CGPoint(x: 202,y: 479),CGPoint(x: 822,y: 479),color(0xffefa9),25)
    let gleams: [(CGFloat,CGFloat,CGFloat)] = [(522,423,174),(481,366,122),(534,308,75),(510,253,30)]
    for (x,y,r) in gleams {
        line(CGPoint(x: x-r,y: y),CGPoint(x: x+r,y: y),y>350 ? gold : color(0xffad66),21)
    }
    }
    g.addPath(square)
    g.setStrokeColor(color(0xb7dcea,0.30))
    g.setLineWidth(13)
    g.strokePath()
    let name = "icon_\(size)x\(size)" + (scale == 1 ? "" : "@2x") + ".png"
    let url = out.appendingPathComponent(name) as CFURL
    let dst = CGImageDestinationCreateWithURL(url, UTType.png.identifier as CFString, 1,nil)!
    CGImageDestinationAddImage(dst,g.makeImage()!,nil)
    guard CGImageDestinationFinalize(dst) else {throw CocoaError(.fileWriteUnknown)}
}
for size in [16,32,128,256,512] {for scale in [1,2] {try render(size,scale)}}
