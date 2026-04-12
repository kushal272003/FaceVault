import React, { useState } from 'react'
import { ResultGalleryProps } from '../types'
import ConfidenceBadge from './ConfidenceBadge'
import { getResultImageUrl, getDownloadUrl } from '../services/api'

function ResultGallery({
  matches,
  summary,
  totalProcessed,
  baseUrl,
  jobId,
}: ResultGalleryProps) {

  // ✅ STATE for Threshold Slider (Default 60%)
  const [threshold, setThreshold] = useState(60)

  // ✅ LOGIC: Filter matches based on slider
  const filteredMatches = matches.filter(m => (m.confidence * 100) >= threshold)

  if (!matches || matches.length === 0) {
    return (
      <div className="text-center py-20">
        <h2 className="text-2xl font-bold mb-4 text-white">🔍 No Matches Found</h2>
        <p className="text-slate-400">
          We processed {totalProcessed} images but found no matching faces.
        </p>
      </div>
    )
  }

  return (
    <div>

      {/* ─── CONTROLS BAR ───────────────────────────── */}
      <div className="bg-slate-800/80 border border-slate-700 rounded-2xl p-6 mb-8 shadow-lg flex flex-wrap justify-between items-center gap-6 backdrop-blur-md sticky top-4 z-10">
        
        {/* Slider Section */}
        <div className="flex-1 min-w-[200px]">
          <div className="flex justify-between mb-2">
            <label className="text-sm font-semibold text-slate-300">
              Confidence Threshold
            </label>
            <span className="text-sm font-bold text-blue-400">
              {threshold}%
            </span>
          </div>
          
          <input
            type="range"
            min="0"
            max="100"
            value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))}
            className="w-full h-2 bg-slate-700 rounded-lg appearance-none cursor-pointer accent-blue-500"
          />
          
          <p className="text-xs text-slate-500 mt-2">
            Showing matches with ≥ {threshold}% confidence
          </p>
        </div>

        {/* Stats & Action */}
        <div className="flex items-center gap-6">
          <div className="text-right">
            <p className="text-2xl font-bold text-white">
              {filteredMatches.length} <span className="text-slate-500 text-lg">/ {matches.length}</span>
            </p>
            <p className="text-xs text-slate-400 uppercase tracking-wide">
              Matches Visible
            </p>
          </div>

          <a
            href={getDownloadUrl(jobId)}
            download
            className={`
              px-6 py-3 rounded-xl font-bold flex items-center gap-2 transition-all shadow-lg
              ${filteredMatches.length > 0 
                ? 'bg-green-600 hover:bg-green-700 text-white hover:shadow-green-500/30' 
                : 'bg-slate-700 text-slate-500 cursor-not-allowed'}
            `}
          >
            ⬇️ Download ZIP
          </a>
        </div>
      </div>

      {/* ─── SUMMARY (Optional: Hide if filtering hides everything) ─── */}
      {summary && filteredMatches.length > 0 && (
        <div className="bg-slate-800 border border-slate-700 rounded-2xl p-6 mb-10 shadow-lg">
          <h3 className="text-xl font-semibold mb-4 text-white">
            📊 Job Statistics
          </h3>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm">
            <StatBox label="Total Processed" value={totalProcessed} />
            <StatBox label="Highest Score" value={`${summary.highest_confidence}%`} color="text-green-400" />
            <StatBox label="Average Score" value={`${summary.average_confidence}%`} color="text-blue-400" />
            <StatBox label="Match Rate" value={`${summary.match_rate}%`} />
          </div>
        </div>
      )}

      {/* ─── GRID ───────────────────────────────────── */}
      {filteredMatches.length === 0 ? (
        <div className="text-center py-20 border-2 border-dashed border-slate-700 rounded-2xl">
          <p className="text-xl text-slate-400">
            No matches above {threshold}% confidence.
          </p>
          <p className="text-sm text-slate-600 mt-2">
            Try lowering the threshold slider.
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-6">
          {filteredMatches.map((match, index) => (
            <div
              key={`${match.filename}-${index}`}
              className="group bg-slate-900 border border-slate-700 rounded-2xl overflow-hidden shadow-lg hover:-translate-y-1 transition-all duration-300 hover:shadow-blue-500/10"
            >
              <div className="relative h-48 overflow-hidden bg-black">
                <img
                  src={getResultImageUrl(match.image_url)}
                  alt={match.filename}
                  className="w-full h-full object-cover transition-transform duration-500 group-hover:scale-110"
                />
                <div className="absolute top-3 right-3">
                  <ConfidenceBadge confidence={match.confidence} />
                </div>
              </div>

              <div className="p-4">
                <p className="font-semibold text-white truncate" title={match.filename}>
                  📷 {match.filename}
                </p>
                <div className="flex justify-between items-center mt-2">
                  <p className="text-xs text-slate-400">
                    Dist: {match.distance.toFixed(3)}
                  </p>
                  <span className="text-xs font-mono text-slate-500">
                    #{index + 1}
                  </span>
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

    </div>
  )
}

// Simple Helper Component for Stats
const StatBox = ({ label, value, color = "text-white" }: { label: string, value: string | number, color?: string }) => (
  <div className="bg-slate-900 rounded-lg p-3 border border-slate-700 text-center">
    <p className="text-slate-400 text-xs uppercase mb-1">{label}</p>
    <p className={`text-lg font-bold ${color}`}>{value}</p>
  </div>
)

export default ResultGallery