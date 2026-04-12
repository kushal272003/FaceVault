/**
 * FaceVaultAI — Confidence Badge Component
 *
 * A visual indicator for the match confidence score.
 * Displays the percentage with a color-coded background.
 *
 * Logic:
 * - High confidence (> 80%): Green
 * - Medium confidence (50-80%): Yellow/Orange
 * - Low confidence (< 50%): Red/Gray
 */

import React from 'react';
import { ConfidenceBadgeProps } from '../types';

function ConfidenceBadge({ confidence, size = 'medium' }: ConfidenceBadgeProps) {

    // ============================================
    // Logic: Determine Color Based on Score
    // ============================================

    /**
     * getBadgeStyle — Returns the color styles based on confidence.
     * 
     * @param score - Confidence value (0.0 to 1.0)
     */
    const getBadgeStyle = (score: number): React.CSSProperties => {
        // High Confidence (> 80%) -> Green
        if (score >= 0.8) {
            return {
                backgroundColor: '#dcfce7', // Light green bg
                color: '#166534',           // Dark green text
                border: '1px solid #bbf7d0' // Green border
            };
        }
        
        // Medium Confidence (50% to 79%) -> Yellow/Orange
        if (score >= 0.5) {
            return {
                backgroundColor: '#fef9c3', // Light yellow bg
                color: '#854d0e',           // Dark yellow/brown text
                border: '1px solid #fde047' // Yellow border
            };
        }

        // Low Confidence (< 50%) -> Red/Gray
        return {
            backgroundColor: '#fee2e2', // Light red bg
            color: '#991b1b',           // Dark red text
            border: '1px solid #fecaca' // Red border
        };
    };

    // ============================================
    // Logic: Determine Size
    // ============================================

    const getSizeStyle = (): React.CSSProperties => {
        switch (size) {
            case 'small':
                return { fontSize: '11px', padding: '2px 6px' };
            case 'large':
                return { fontSize: '14px', padding: '6px 12px' };
            default: // medium
                return { fontSize: '12px', padding: '4px 8px' };
        }
    };

    // ============================================
    // Render
    // ============================================

    // Convert 0.8523 -> "85%"
    const percentage = Math.round(confidence * 100);

    return (
        <span style={{
            ...styles.badge,
            ...getBadgeStyle(confidence),
            ...getSizeStyle()
        }}>
            {percentage}% Match
        </span>
    );
}

// ============================================
// Base Styles
// ============================================

const styles: Record<string, React.CSSProperties> = {
    badge: {
        borderRadius: '12px',
        fontWeight: 'bold',
        display: 'inline-block',
        fontFamily: 'monospace', // Makes numbers look aligned
    }
};

export default ConfidenceBadge;