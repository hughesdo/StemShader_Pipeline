// Smooth audio amplitude from iChannel0
float getAudio()
{
    float sum = 0.0;
    for(int i = 0; i < 12; i++)
        sum += texture(iChannel0, vec2(float(i) / 12.0, 0.25)).r;
    return sum / 12.0;
}

vec3 hueShift(vec3 col, float a)
{
    const vec3 k = vec3(0.57735);
    float c = cos(a), s = sin(a);
    return col * c + cross(k, col) * s + k * dot(k, col) * (1.0 - c);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord)
{
    float raw = getAudio();
    // Punchier curve, then smoothed so it vibrates instead of jolting
    float audio = smoothstep(0.05, 0.9, raw);
    audio = pow(audio, 0.7);
    // Continuous shimmer riding on the audio level
    float vib = audio * sin(iTime * 9.0) * 0.5 + audio * sin(iTime * 23.0) * 0.25;

    float t = iTime + vib * 0.4;

    fragColor = vec4(0.0);
    vec3 p, v;
    float l;

    // Audio drives the structure: zoom pushes in, step size tightens, frequency swells
    float zoom = 2.0 - audio * 0.7;
    float step = 0.03 * (1.0 + audio * 0.8);
    float freq = 8.0 + audio * 2.5;

    for(float i = 0.0, z = 0.0, d = 0.0; i++ < 1e2;
        fragColor += (cos(v.z + l * vec4(3, 2, 1, 0)) + 1.0) / d)
    {
        p = z * (vec3(fragCoord, 1.0) * 2.0 - vec3(iResolution.xy, 1.0).xyy) / iResolution.y;
        p.z += zoom;

        // Rotate xz so the atan wrap (±π seam) sits behind the view
        float a = 2.4;
        p.xz *= mat2(cos(a), -sin(a), sin(a), cos(a));

        v = vec3(atan(p.x, p.z), atan(p.y, length(p.xz)), log(l = length(p))) * freq + t;
        z += d = length(cos(v) + sin(v.yzx + v + t - l)) * l * step;
    }

    fragColor = tanh(fragColor / 8e3);

    // Hue drifts on a timer, swings harder when loud
    fragColor.rgb = hueShift(fragColor.rgb, iTime * 0.1 + audio * 1.2);
}