function status = process_round1(varargin)
%PROCESS_ROUND1  IEEE SP Cup 2027 FaceVitals, Round 1 (heart rate) - MATLAB entry point.
%   The pipeline is implemented in Python (allowed by the rule book: "keep the same file names and
%   structure"). This wrapper calls process_round1.py with the same arguments.
%
%   process_round1('--split', 'test', '--out', 'Round1_Baseline')
%   process_round1('--input', 'target_video.mp4', '--out', 'results')
%
%   Requires the project virtual environment (.venv) created as described in README.md.
    here = fileparts(mfilename('fullpath'));
    if ispc
        py = fullfile(here, '.venv', 'Scripts', 'python.exe');
    else
        py = fullfile(here, '.venv', 'bin', 'python');
    end
    if ~isfile(py)
        py = 'python';
    end
    args = strjoin(cellfun(@(a) ['"' a '"'], varargin, 'UniformOutput', false), ' ');
    cmd = sprintf('"%s" "%s" %s', py, fullfile(here, 'process_round1.py'), args);
    status = system(cmd);
end
