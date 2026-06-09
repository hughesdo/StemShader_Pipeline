// NeuroSpiral DepthBloom with Sliding Rainbow Colors + Audio Reactivity
void mainImage_orig(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;
    float t = iTime * 0.5;
    
    // Simple volume-based audio reactivity from Channel 0
    float volume = texture(iChannel0, vec2(0.5, 0.25)).x;  // Overall volume level
    
    // Color sliding parameters driven by volume
    float colorSlideSpeed = 1.0 + volume * 2.0;  // Volume controls slide speed
    float colorOffset = t * colorSlideSpeed;      // Simple time-based sliding
    float colorIntensity = 0.8 + volume * 0.3;   // Volume boosts color intensity
    
    vec3 col = vec3(0.0);
    
    for (int i = 0; i < 5; i++) {
        float depth = float(i) / 5.0;
        vec2 offsetUV = uv * (1.0 - 0.2 * depth);
        float r = length(offsetUV);
        float a = atan(offsetUV.y, offsetUV.x) + depth * 3.0 * sin(t * 0.6 + r * 12.0);
        
        // Original animation pattern (unchanged)
        float s = sin(8.0 * a + 4.0 * log(r + 0.01) + t * 2.0);
        float ring = smoothstep(0.03, 0.0, abs(fract(r * 10.0 - s) - 0.5));
        float glow = exp(-30.0 * abs(r - 0.3 - 0.1 * sin(t * 2.0 + a * 3.0)));
        
        // NEW: Colors flow along the spiral path itself
        // Use the angle and spiral parameters to create color flow along the curves
        float spiralPath = a + depth * 3.0 * sin(t * 0.6 + r * 12.0); // Same as animation path
        float colorPosition = spiralPath + colorOffset; // Colors move along this path
        
        // Create rainbow that flows along the spiral lines
        float hue = fract(colorPosition * 0.15 + r * 0.3); // Colors follow the spiral geometry
        
        // Generate rainbow colors that flow along the spiral paths
        vec3 layerCol = 0.5 + 0.5 * cos(6.2831 * (hue + vec3(0.0, 0.33, 0.67)));
        layerCol *= colorIntensity;  // Audio-reactive intensity
        
        col += (ring + glow) * layerCol * (1.0 - depth);
    }
    
    // Subtle volume-reactive ambient lighting
    col += vec3(0.015 + volume * 0.02);
    col = pow(col, vec3(0.8));
    fragColor = vec4(col, 1.0);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec4 tcol = vec4(0.0);
    const int AA = 4;
    for (int mx = 0; mx < AA; mx++)
    for (int nx = 0; nx < AA; nx++) {
        vec2 o = vec2(float(mx), float(nx)) / float(AA) - 0.5;
        vec4 pixel; 
        mainImage_orig(pixel, fragCoord + o);
        tcol += clamp(pixel, 0.0, 1.0);
    }
    fragColor = tcol / float(AA * AA);
}