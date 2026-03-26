/**
 * EUDIS Drone Detection Mesh - ESP32-S3 Acoustic Edge Node
 * Target Platform: Heavy-ICE, COTS-Hover, Agile-FPV Classification
 * 
 * Uses hardware-accelerated float math on ESP32-S3 to distinguish distinct 
 * acoustic profiles without consuming memory for massive FFTs.
 */

#include <stdio.h>
#include <math.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "driver/i2s.h"
#include "esp_dsp.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_system.h" 

#define SIMULATION_MODE 1

static const char *TAG = "ACOUSTIC_EDGE_MULTI_CLASS";

#define SAMPLE_RATE 16000
#define NUM_SAMPLES 1024 

// Acoustic Target Frequencies mapped to physical constraints 
#define NUM_ICE_TARGETS 4
float ice_target_frequencies[NUM_ICE_TARGETS] = {133.0f, 266.0f, 400.0f, 533.0f}; // Shahed MD-550

// COTS Blade Pass Frequency (Usually hovering around 160-220Hz, very stable)
#define NUM_COTS_TARGETS 2
float cots_target_frequencies[NUM_COTS_TARGETS] = {180.0f, 360.0f}; // DJI Mavic

// FPV Drones operate at enormous RPMs. BPF often >300Hz, but extremely unstable (chaotic doppler shifts)
#define NUM_FPV_TARGETS 2
float fpv_target_frequencies[NUM_FPV_TARGETS] = {350.0f, 700.0f}; // Generic Racer Drone

#define THREAT_RATIO_THRESHOLD 0.12f 

// Hardware configuration
#define I2S_PORT (i2s_port_t)0
#define I2S_WS 15
#define I2S_SD 32
#define I2S_SCK 14

#pragma pack(push, 1)
typedef struct {
    uint32_t threat_id;         
    uint8_t  threat_class_enum; // 1: Heavy-ICE, 2: COTS-Hover, 3: Agile-FPV
    float    tonal_ratio_score;
    float    doppler_variance;  // Important metric for classifying Agile-FPV    
    uint32_t timestamp_ms;      
} BLE_Threat_Payload_t;
#pragma pack(pop)

// Struct strictly for Goertzel computations
typedef struct {
    float coeff;
    float q1;
    float q2;
} GoertzelState;

GoertzelState ice_states[NUM_ICE_TARGETS];
GoertzelState cots_states[NUM_COTS_TARGETS];
GoertzelState fpv_states[NUM_FPV_TARGETS];

// Tracking history arrays for variance calculation
#define HISTORY_LEN 10
float fpv_history_buffer[HISTORY_LEN];
float cots_history_buffer[HISTORY_LEN];
int history_idx = 0;

void init_goertzel_array(GoertzelState* states, float* targets, int count) {
    for (int i = 0; i < count; i++) {
        float k = 0.5f + ((float)NUM_SAMPLES * targets[i]) / SAMPLE_RATE;
        float omega = (2.0f * M_PI * k) / NUM_SAMPLES;
        states[i].coeff = 2.0f * cosf(omega);
        states[i].q1 = 0;
        states[i].q2 = 0;
    }
}

void process_goertzel_array(int16_t* samples, GoertzelState* states, int count, float* out_magnitudes) {
    for (int j = 0; j < count; j++) {
        states[j].q1 = 0;
        states[j].q2 = 0;
    }

    for (int i = 0; i < NUM_SAMPLES; i++) {
        float sample = (float)samples[i] / 32768.0f;
        
        for (int j = 0; j < count; j++) {
            float q0 = states[j].coeff * states[j].q1 - states[j].q2 + sample;
            states[j].q2 = states[j].q1;
            states[j].q1 = q0;
        }
    }

    for (int j = 0; j < count; j++) {
        float q1 = states[j].q1;
        float q2 = states[j].q2;
        out_magnitudes[j] = (q1 * q1) + (q2 * q2) - (states[j].coeff * q1 * q2);
    }
}

float calculate_variance(float* array, int n) {
    if (n <= 1) return 0.0f;
    float sum = 0.0f, mean, variance = 0.0f;
    for (int i = 0; i < n; ++i) sum += array[i];
    mean = sum / n;
    for (int i = 0; i < n; ++i) variance += powf(array[i] - mean, 2);
    return variance / n;
}

// ----------------------------------------------------------------------------------
// HEAVILY COMMENTED OPERATIONAL LOGIC AS REQUESTED FOR THE 3 CATEGORIES
// ----------------------------------------------------------------------------------
void acoustic_processing_task(void *pvParameters) {
    int16_t audio_buffer[NUM_SAMPLES];
    
    float ice_mags[NUM_ICE_TARGETS];
    float cots_mags[NUM_COTS_TARGETS];
    float fpv_mags[NUM_FPV_TARGETS];
    
    init_goertzel_array(ice_states, ice_target_frequencies, NUM_ICE_TARGETS);
    init_goertzel_array(cots_states, cots_target_frequencies, NUM_COTS_TARGETS);
    init_goertzel_array(fpv_states, fpv_target_frequencies, NUM_FPV_TARGETS);
    
    ESP_LOGI(TAG, "Multi-Class Profiles Loaded. BPF Variance Tracking Active.");

    while (1) {
        #if SIMULATION_MODE
            // Fake realistic data capture
            for(int i=0; i<NUM_SAMPLES; i++) audio_buffer[i] = (int16_t)(rand() % 1000); 
            vTaskDelay(pdMS_TO_TICKS(64));
        #endif

        // Step 1: Broad Energy Estimate
        float broadband_energy = 0;
        for (int i=0; i<NUM_SAMPLES; i++) {
            float val = (float)audio_buffer[i]/32768.0f;
            broadband_energy += val*val;
        }
        float scaled_broadband = broadband_energy * (NUM_SAMPLES / 2.0f);
        if (scaled_broadband < 0.0001f) continue;

        // Step 2: Parallel Goertzel Filtering
        process_goertzel_array(audio_buffer, ice_states, NUM_ICE_TARGETS, ice_mags);
        process_goertzel_array(audio_buffer, cots_states, NUM_COTS_TARGETS, cots_mags);
        process_goertzel_array(audio_buffer, fpv_states, NUM_FPV_TARGETS, fpv_mags);

        float sum_ice = 0, sum_cots = 0, sum_fpv = 0;
        for(int i=0; i<NUM_ICE_TARGETS; i++) sum_ice += ice_mags[i];
        for(int i=0; i<NUM_COTS_TARGETS; i++) sum_cots += cots_mags[i];
        for(int i=0; i<NUM_FPV_TARGETS; i++) sum_fpv += fpv_mags[i];

        // Step 3: Variance Buffer Tracking (The core logic mapping for Agile vs COTS)
        fpv_history_buffer[history_idx] = sum_fpv;
        cots_history_buffer[history_idx] = sum_cots;
        history_idx = (history_idx + 1) % HISTORY_LEN;

        float cots_variance = calculate_variance(cots_history_buffer, HISTORY_LEN);
        float fpv_variance = calculate_variance(fpv_history_buffer, HISTORY_LEN);

        // Step 4: Class Evaluation 
        uint8_t detected_class = 0;
        float final_score = 0;
        float final_doppler = 0;

        if ((sum_ice / scaled_broadband) > THREAT_RATIO_THRESHOLD) {
            // CLASS 1: Heavy-ICE (Dyp, repeterende moped-lyd med massive harmoniske peaks)
            detected_class = 1;
            final_score = (sum_ice / scaled_broadband);
            ESP_LOGW(TAG, "DETECTED: Heavy-ICE (Shahed/Shadow)");
        } 
        else if ((sum_cots / scaled_broadband) > THREAT_RATIO_THRESHOLD && cots_variance < 0.5f) {
            // CLASS 2: COTS-Hover (Svært smale, stabile og forutsigbare overtoner. Lav varians)
            detected_class = 2;
            final_score = (sum_cots / scaled_broadband);
            ESP_LOGW(TAG, "DETECTED: COTS-Hover (DJI - High Stability)");
        }
        else if ((sum_fpv / scaled_broadband) > THREAT_RATIO_THRESHOLD && fpv_variance > 1.5f) {
            // CLASS 3: Agile-FPV (Høy BPF med brå kaotiske endringer / kontinuerlig Doppler skift)
            detected_class = 3;
            final_score = (sum_fpv / scaled_broadband);
            final_doppler = fpv_variance; // Export the chaos metric!
            ESP_LOGW(TAG, "DETECTED: Agile-FPV (Racer - Chaotic Doppler)");
        }

        if (detected_class > 0) {
            BLE_Threat_Payload_t payload;
            payload.threat_id = (uint32_t)esp_random(); 
            payload.threat_class_enum = detected_class;
            payload.tonal_ratio_score = final_score;
            payload.doppler_variance = final_doppler;
            payload.timestamp_ms = (uint32_t)(esp_timer_get_time() / 1000);
            
            // dispatch_ble_mesh_payload(&payload, sizeof(payload));
        }

        vTaskDelay(pdMS_TO_TICKS(5));
    }
}

extern "C" void app_main(void) {
    ESP_LOGI(TAG, "Starting EUDIS Acoustic Edge Processing Node (ESP32-S3)");
    xTaskCreatePinnedToCore(acoustic_processing_task, "AcousticDSP", 8192, NULL, 5, NULL, 1);
}
