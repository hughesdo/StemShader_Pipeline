/*
    "Waveform" by @XorDev
    Adapted for the PAZe sprite compositor:
      - mirror/reflection removed (r forced to 0; the ++p side-effect is kept)
      - audio sample "mid-pointed" (2*r - 1) so the full waveform line reacts,
        not just one side. iChannel0 = BufferA, which holds the scrolling
        time-domain waveform (0.5 = silence) written by WaveForm_BufferA.
*/
void mainImage(out vec4 O, vec2 I)
{
    //Raymarch iterator, step distance, depth and reflection
    float i, d, z, r;
    //Clear fragcolor and raymarch 90 steps
    for(O*= i; i++<9e1;
    //Pick color and attenuate
    O += (cos(z*.5+iTime+vec4(0,2,4,3))+1.3)/d/z)
    {
        //Raymarch sample point
        vec3 R = iResolution.xyy,
         p = z * normalize(vec3(I+I,0) - R);
        //Keep the original ++p shift, but drop the reflection (no mirror)
        ++p; r = 0.;
        //Music only: sample the waveform and centre it on its midpoint so the
        //whole line is audio-reactive (was dead on one side with raw FFT data)
        p.y += r+r-4.*(texture(iChannel0, vec2((p.x+6.5)/15.,(-p.z-3.)*5e1/R.y)).r*2.-1.);
        //Step forward
        z += d = .1*(.1*r+abs(p.y)/(1.+r+r+r*r) + max(d=p.z+3.,-d*.1));
    }
    //Tanh tonemapping
    O = tanh(O/9e2);
}
